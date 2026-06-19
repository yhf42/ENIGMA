import os
import time
from typing import Any, Dict, List, Optional, Tuple
import wandb
import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from models.utils.optim import LinearWarmupCosineAnnealingLR
from datamodule.TextTimeSeqBrainTabularDataset import TextTimeSeqImgTabDataset
from datamodule.transform_fn import hard_img_train_transform
from datamodule.variables import ADNIVar
from models.network.BGE_DPM_encoder import BGEDPMEncoder
from models.clip.loss import MMAlignCLIPLoss
from models.utils.metrics import classification_metrics, save_metrics


def _cfg_get(args, new_name: str, old_name: str, default):
    if hasattr(args, new_name):
        return getattr(args, new_name)
    return getattr(args, old_name, default)


class BGEDPMEncoderLitModule(pl.LightningModule):
    def __init__(self, hparams: DictConfig) -> None:
        super().__init__()
        self.save_hyperparameters(hparams)

        self.seq_len = self.hparams.seq_len
        self.num_classes = self.hparams.num_cls

        self.encoder = BGEDPMEncoder(self.hparams)
        embed_dim = getattr(self.hparams, "graph_in_dim", self.encoder.image_dim)
        self.clip_input_fn = getattr(self.hparams, "clip_input_fn", "cls")
        self.dpm_feat_dim = int(_cfg_get(self.hparams, "dpm_d_proto", "pmn_d_proto", 1024))
        if self.clip_input_fn == "cls":
            cls_base_dim = embed_dim
        elif self.clip_input_fn == "avg_pool":
            cls_base_dim = embed_dim * 2
        else:
            raise ValueError(f"Unsupported clip_input_fn: {self.clip_input_fn}")
        cls_input_dim = cls_base_dim * 2
        hidden_dim = getattr(self.hparams, "cls_mlp_hidden_dim", cls_input_dim)
        self.cls_mlp = nn.Sequential(
            nn.Linear(cls_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_classes),
        )
        dpm_use_text_memory = bool(_cfg_get(self.hparams, "dpm_use_text_memory", "pmn_use_text_memory", True))
        dpm_in_dim = 2 * self.dpm_feat_dim if dpm_use_text_memory else self.dpm_feat_dim
        self.dpm_proj = nn.Linear(dpm_in_dim, cls_base_dim, bias=False)

        # loss function
        self.loss_dict = set(
            getattr(
                self.hparams,
                "loss_dict",
                getattr(
                    self.hparams,
                    "loss_list",
                    ["loss_cls", "loss_clip", "loss_dpm"],
                ),
            )
        )
        self.criterion_cls = nn.CrossEntropyLoss()
        self.loss_cls_weight = float(getattr(self.hparams, "loss_cls_weight", 1.0))
        self.loss_clip_weight = float(getattr(self.hparams, "loss_clip_weight", 0.0))
        self.loss_dpm_weight = float(_cfg_get(self.hparams, "loss_dpm_weight", "loss_pmn_weight", 0.0))
        self.clip_text_fn = getattr(self.hparams, "clip_text_fn", "bioMedCLIP")
        self.temperature = getattr(self.hparams, "temperature", 0.07)
        self.lambda_0 = getattr(self.hparams, "lambda_0", 0.5)

        enable_text_encoder = bool(getattr(self.hparams, "enable_text_encoder", self.loss_clip_weight != 0))
        self.criterion_clip = None
        if enable_text_encoder:
            self.criterion_clip = MMAlignCLIPLoss(
                self.hparams,
                in_dim=embed_dim,
                clip_text_fn=self.clip_text_fn,
                temperature=self.temperature,
                lambda_0=self.lambda_0,
            )

        # metrics
        task = "binary" if self.num_classes == 2 else "multiclass"
        self.acc_train = torchmetrics.Accuracy(task=task, num_classes=self.num_classes)
        self.acc_val = torchmetrics.Accuracy(task=task, num_classes=self.num_classes)
        self.acc_test = torchmetrics.Accuracy(task=task, num_classes=self.num_classes)

        self.auc_train = torchmetrics.AUROC(task=task, num_classes=self.num_classes)
        self.auc_val = torchmetrics.AUROC(task=task, num_classes=self.num_classes)
        self.auc_test = torchmetrics.AUROC(task=task, num_classes=self.num_classes)

        self.val_outputs: List[Dict[str, torch.Tensor]] = []
        self.test_outputs: List[Dict[str, torch.Tensor]] = []

    def _encode_text(self, x_text: Optional[List[List[str]]], device, dtype) -> Optional[torch.Tensor]:
        """Encode all-time text into token embeddings with shape (B, T, N_txt, dm)."""
        if x_text is None:
            return None
        if len(x_text) == 0:
            return None
        if self.criterion_clip is None:
            raise RuntimeError("Text encoder is disabled; set enable_text_encoder=true for text-memory training.")

        bsz = len(x_text)
        seq_len = len(x_text[0])
        encoder = self.criterion_clip.text_encoder.encoder
        if any(len(seq) != seq_len for seq in x_text):
            raise ValueError("x_text must have a consistent sequence length for all samples.")

        texts_all = [str(text) for seq in x_text for text in seq]
        with torch.no_grad():
            _, text_embd = encoder.encode_with_tokens(texts_all)
        text_embd = text_embd.to(device=device, dtype=dtype)
        return text_embd.reshape(bsz, seq_len, text_embd.shape[1], text_embd.shape[2])

    def forward(
        self,
        x_img: torch.Tensor,
        x_tab: torch.Tensor,
        x_meta: torch.Tensor,
        obs_time: torch.Tensor,
        query_time: torch.Tensor,
        tab_mask: torch.Tensor | None = None,
        return_all: bool = True,
        x_text: Optional[List[List[str]]] = None,
    ) -> Dict[str, torch.Tensor]:
        if x_text is None:
            feats = self.encoder(
                x_img=x_img,
                x_tab=x_tab,
                x_meta=x_meta,
                obs_time=obs_time,
                query_time=query_time,
                tab_mask=tab_mask,
                return_all=return_all,
            )
        else:
            text_embd = self._encode_text(x_text, x_img.device, x_img.dtype)
            feats = self.encoder(
                x_img=x_img,
                x_tab=x_tab,
                x_meta=x_meta,
                obs_time=obs_time,
                query_time=query_time,
                tab_mask=tab_mask,
                return_all=return_all,
                text_embd=text_embd,
            )
        cls_base_feat = self._get_classifier_base_feat(feats)
        time_embd = self.get_time_embd(feats)
        bsz, seq_len, _ = time_embd.shape
        expected = bsz * seq_len
        if cls_base_feat.shape[0] != expected:
            raise ValueError(
                f"Classifier feature length mismatch: got {cls_base_feat.shape[0]}, expected {expected}."
            )
        dpm_summary = feats.get("dpm_selected_summary_token")
        if dpm_summary is None:
            raise ValueError("DPM branch requires `dpm_selected_summary_token`, but got None.")
        proto_feat = self.dpm_proj(dpm_summary)
        proto_feat = proto_feat.unsqueeze(1).expand(bsz, seq_len, -1).reshape(bsz * seq_len, -1)
        proto_feat = proto_feat.to(device=cls_base_feat.device, dtype=cls_base_feat.dtype)
        cls_feat = torch.cat([cls_base_feat, proto_feat], dim=-1)
        feats["cls_logits"] = self.cls_mlp(cls_feat)
        return feats

    def _get_classifier_base_feat(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.clip_input_fn == "cls":
            cls_token = outputs.get("cls_token")
            if cls_token is None:
                raise ValueError("clip_input_fn=cls requires graph_cl_token to output cls_token.")
            if cls_token.dim() == 4:
                cls_token = cls_token.squeeze(dim=2)
            if cls_token.dim() != 3:
                raise ValueError(f"Unexpected cls_token shape: {tuple(cls_token.shape)}")
            bsz, seq_len, dm = cls_token.shape
            return cls_token.reshape(bsz * seq_len, dm)
        raise ValueError(f"Unsupported clip_input_fn: {self.clip_input_fn}")

    def get_input(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        seq_len = self.seq_len
        img_full = batch["img"][:, :seq_len]
        tab_full = batch["tab"][:, :seq_len]
        missing_full = batch["missing_mask"][:, :seq_len]
        meta_full = batch.get("meta_data", None)
        captions = batch.get("caption", None)
        labels = batch["label"][:, :seq_len]
        time = batch["time"][:, :seq_len]

        if meta_full is None:
            raise ValueError("Batch missing meta_data; ensure dataset returns meta_data after metadata refactor.")
        if captions is None:
            raise ValueError("Batch missing caption; ensure dataset returns caption for CLIP alignment.")
        meta_full = meta_full[:, :seq_len]
        x_meta = meta_full[:, 0:1, :]
        if isinstance(captions, (list, tuple)) and captions and isinstance(captions[0], (list, tuple)):
            if len(captions) == seq_len and len(captions[0]) == img_full.shape[0]:
                captions = list(map(list, zip(*captions)))
        x_text = [list(caption)[:seq_len] for caption in captions]

        x_img = img_full[:, : seq_len - 1]
        tab_missing = missing_full
        tab_mask = (~tab_missing[:, : seq_len - 1]).bool()
        x_tab = tab_full[:, : seq_len - 1, :] * tab_mask.float()
        obs_time = time[:, : seq_len - 1]
        query_time = time[:, -1:]
        label_target = labels[:, -1]
        return {
            "x_img": x_img,
            "x_tab": x_tab,
            "x_meta": x_meta,
            "obs_time": obs_time,
            "query_time": query_time,
            "tab_mask": tab_mask,
            "label_all": labels,
            "label_target": label_target,
            "x_text": x_text,
        }

    def _should_compute_clip_loss(self) -> bool:
        return self.loss_clip_weight > 0

    def _should_compute_dpm_loss(self) -> bool:
        return ({"loss_dpm", "loss_pmn"} & self.loss_dict) and self.loss_dpm_weight > 0

    def _flatten_text(self, x_text: List[List[str]], seq_len: int) -> List[str]:
        texts: List[str] = []
        for caption_seq in x_text:
            for text in caption_seq[:seq_len]:
                texts.append(str(text))
        return texts

    def _get_clip_inputs(
        self,
        outputs: Dict[str, torch.Tensor],
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, List[str]]:
        clip_embd = self.get_time_embd(outputs)

        bsz, seq_len, dm = clip_embd.shape
        clip_embd = clip_embd.reshape(bsz * seq_len, dm)
        texts = self._flatten_text(inputs["x_text"], seq_len)
        return clip_embd, texts

    def get_time_embd(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.clip_input_fn == "cls":
            cls_token = outputs.get("cls_token")
            if cls_token is None:
                raise ValueError("clip_input_fn=cls requires graph_cl_token to output cls_token.")
            if cls_token.dim() == 4:
                cls_token = cls_token.squeeze(dim=2)
            if cls_token.dim() != 3:
                raise ValueError(f"Unexpected cls_token shape: {tuple(cls_token.shape)}")
            return cls_token
        if self.clip_input_fn == "avg_pool":
            tab_feat = outputs["tab_embd"]
            img_feat = outputs["img_embd"]
            return torch.cat([tab_feat, img_feat], dim=2).mean(dim=2, keepdim=False)
        raise ValueError(f"Unsupported clip_input_fn: {self.clip_input_fn}")

    def get_loss(
        self, outputs: Dict[str, torch.Tensor], inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        losses: Dict[str, torch.Tensor] = {}
        loss_total = torch.tensor(0.0, device=self.device)

        if self.loss_cls_weight != 0:
            bsz, seq_len = inputs["label_all"].shape
            loss_cls = self.criterion_cls(outputs["cls_logits"], inputs["label_all"].reshape(bsz * seq_len))
            losses["loss_cls"] = loss_cls
            loss_total = loss_total + loss_cls * self.loss_cls_weight

        if self.loss_clip_weight != 0:
            clip_embd, texts = self._get_clip_inputs(outputs, inputs)
            loss_clip = self.criterion_clip(clip_embd, texts)
            losses["loss_clip"] = loss_clip
            loss_total = loss_total + loss_clip * self.loss_clip_weight

        if self._should_compute_dpm_loss():
            loss_dpm = outputs.get("dpm_loss")
            if loss_dpm is not None:
                losses["loss_dpm"] = loss_dpm
                loss_total = loss_total + loss_dpm * self.loss_dpm_weight

        return loss_total, losses

    def _get_cls_probs(self, outputs: Dict[str, torch.Tensor], inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        bsz, seq_len = inputs["label_all"].shape
        logits = outputs["cls_logits"].reshape(bsz, seq_len, -1)[:, -1]
        return torch.softmax(logits.detach(), dim=1)

    def get_cls_pred(self, outputs: Dict[str, torch.Tensor], inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        probs = self._get_cls_probs(outputs, inputs)
        if self.num_classes == 2:
            probs = probs[:, 1]
        return probs

    def training_step(self, batch: Dict[str, Any], _) -> torch.Tensor:
        inputs = self.get_input(batch)
        outputs = self.forward(
            x_img=inputs["x_img"],
            x_tab=inputs["x_tab"],
            x_meta=inputs["x_meta"],
            obs_time=inputs["obs_time"],
            query_time=inputs["query_time"],
            tab_mask=inputs["tab_mask"],
            return_all=True,
            x_text=inputs["x_text"],
        )
        loss, losses = self.get_loss(outputs, inputs)

        probs = self.get_cls_pred(outputs, inputs)

        self.acc_train.update(probs, inputs["label_target"])
        self.auc_train.update(probs, inputs["label_target"])
        self.log("eval.train.loss", loss, on_epoch=True, on_step=True)
        for name, val in losses.items():
            self.log(f"eval.train.{name}", val, on_epoch=True, on_step=True)
        return loss

    def on_train_epoch_end(self) -> None:
        train_acc = self.acc_train.compute()
        train_auc = self.auc_train.compute()

        self.log("eval.train.acc", train_acc, on_epoch=True, on_step=False, prog_bar=True, sync_dist=True)
        self.log("eval.train.auc", train_auc, on_epoch=True, on_step=False, prog_bar=True, sync_dist=True)

        self.acc_train.reset()
        self.auc_train.reset()

    def validation_step(self, batch: Dict[str, Any], _) -> None:
        inputs = self.get_input(batch)
        outputs = self.forward(
            x_img=inputs["x_img"],
            x_tab=inputs["x_tab"],
            x_meta=inputs["x_meta"],
            obs_time=inputs["obs_time"],
            query_time=inputs["query_time"],
            tab_mask=inputs["tab_mask"],
            return_all=True,
        )
        loss, losses = self.get_loss(outputs, inputs)

        probs_full = self._get_cls_probs(outputs, inputs)
        probs = probs_full[:, 1] if self.num_classes == 2 else probs_full

        self.acc_val.update(probs, inputs["label_target"])
        self.auc_val.update(probs, inputs["label_target"])
        if not self.trainer.sanity_checking:
            self.val_outputs.append(
                {
                    "prob": probs_full.detach().cpu(),
                    "target": inputs["label_target"].detach().cpu(),
                }
            )
        self.log(
            "eval.val.loss",
            loss,
            on_epoch=True,
            on_step=False,
            batch_size=inputs["label_target"].size(0),
        )
        for name, val in losses.items():
            self.log(
                f"eval.val.{name}",
                val,
                on_epoch=True,
                on_step=False,
                batch_size=inputs["label_target"].size(0),
            )


    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            return
        val_acc = self.acc_val.compute()
        val_auc = self.auc_val.compute()

        self.log("eval.val.acc", val_acc, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("eval.val.auc", val_auc, on_epoch=True, prog_bar=True, sync_dist=True)
        self.acc_val.reset()
        self.auc_val.reset()

        if self.val_outputs:
            probs = torch.cat([o["prob"] for o in self.val_outputs], dim=0).numpy()
            targets = torch.cat([o["target"] for o in self.val_outputs], dim=0).numpy()
            val_metrics = classification_metrics(targets, probs)
            self.log("eval.val.f1_macro", val_metrics["f1_macro"], on_epoch=True, prog_bar=True, sync_dist=True)
        self.val_outputs = []

    def test_step(self, batch: Dict[str, Any], _) -> None:
        inputs = self.get_input(batch)
        outputs = self.forward(
            x_img=inputs["x_img"],
            x_tab=inputs["x_tab"],
            x_meta=inputs["x_meta"],
            obs_time=inputs["obs_time"],
            query_time=inputs["query_time"],
            tab_mask=inputs["tab_mask"],
        )

        probs = self.get_cls_pred(outputs, inputs)

        self.acc_test(probs, inputs["label_target"])
        self.auc_test(probs, inputs["label_target"])

        self.test_outputs.append(
            {
                "prob": probs.detach().cpu(),
                "target": inputs["label_target"].detach().cpu(),
            }
        )

    def on_test_epoch_end(self) -> Dict[str, Any]:
        probs = torch.cat([o["prob"] for o in self.test_outputs], dim=0).numpy()
        targets = torch.cat([o["target"] for o in self.test_outputs], dim=0).numpy()

        metrics = classification_metrics(targets, probs)

        for k, v in metrics.items():
            if k != "confusion_matrix":
                self.log(f"test.{k}", v)

        out_path = os.path.join(self.hparams.logdir, "test_metrics.csv")
        save_metrics(out_path, metrics)
        self.test_outputs = []
        return metrics

    def initialize_scheduler(self, optimizer: torch.optim.Optimizer):
        if self.hparams.scheduler == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(
                self.hparams.dataset_length * self.hparams.cosine_anneal_mult), eta_min=0, last_epoch=-1)
        elif self.hparams.scheduler == 'anneal':
            scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=self.hparams.warmup_epochs,
                                                      max_epochs=self.hparams.max_epochs)
        else:
            raise ValueError('Valid schedulers are "cosine" and "anneal"')

        return scheduler

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = self.initialize_scheduler(optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler
        }


def load_datasets(hparams: DictConfig):
    use_variables_name = getattr(hparams, "use_variables_name", "USE_PRETRAINED_VARIABLES")
    use_variables = getattr(ADNIVar, use_variables_name, ADNIVar.USE_PRETRAINED_VARIABLES)
    process_age = getattr(hparams, "process_age", "default")

    train_dataset = TextTimeSeqImgTabDataset(
        data_path_image=hparams.data_image_path,
        data_path_tabular=hparams.data_tabular_path,
        data_path_caption=hparams.data_path_caption,
        mode="train",
        eval_train_augment_rate=hparams.eval_train_augment_rate,
        corruption_rate=hparams.corruption_rate,
        eval_one_hot=hparams.eval_one_hot,
        img_transform_train=hard_img_train_transform,
        use_variables=use_variables,
        process_age=process_age,
    )

    val_dataset = TextTimeSeqImgTabDataset(
        data_path_image=hparams.data_image_path,
        data_path_tabular=hparams.data_tabular_path,
        data_path_caption=hparams.data_path_caption,
        mode="validation",
        eval_train_augment_rate=hparams.eval_train_augment_rate,
        corruption_rate=hparams.corruption_rate,
        eval_one_hot=hparams.eval_one_hot,
        img_transform_train=hard_img_train_transform,
        use_variables=use_variables,
        process_age=process_age,
    )

    test_dataset = TextTimeSeqImgTabDataset(
        data_path_image=hparams.data_image_path,
        data_path_tabular=hparams.data_tabular_path,
        data_path_caption=hparams.data_path_caption,
        mode="test",
        eval_train_augment_rate=hparams.eval_train_augment_rate,
        corruption_rate=hparams.corruption_rate,
        eval_one_hot=hparams.eval_one_hot,
        img_transform_train=hard_img_train_transform,
        use_variables=use_variables,
        process_age=process_age,
    )

    return train_dataset, val_dataset, test_dataset


def build_callbacks(hparams: DictConfig, logdir: str):
    ckpt_auc = ModelCheckpoint(
        monitor=getattr(hparams, "monitor_metric", "eval.val.auc"),
        mode="max",
        save_top_k=1,
        save_last=bool(getattr(hparams, "save_last", False)),
        save_weights_only=bool(getattr(hparams, "save_weights_only", True)),
        filename=getattr(hparams, "checkpoint_filename", "checkpoint_best-eval.val.auc"),
        dirpath=logdir,
    )
    callbacks = [ckpt_auc]
    if hparams.use_wandb:
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))
    return callbacks


def run(args: DictConfig):
    start = time.time()
    pl.seed_everything(args.seed)

    logdir = HydraConfig.get().runtime.output_dir

    os.makedirs(logdir, exist_ok=True)
    exp_name = os.path.basename(logdir)
    with open_dict(args):
        args.exp_name = exp_name
        args.logdir = logdir

    if args.use_wandb:
        exp_logger = WandbLogger(
            name=exp_name,
            project=args.wandb_project,
            entity=args.wandb_entity,
            save_dir=logdir,
            offline=args.offline,
            group=getattr(args, "wandb_group", None),
        )
    else:
        tensorboard_dir = os.path.join(logdir, "tensorboard")
        os.makedirs(tensorboard_dir, exist_ok=True)
        exp_logger = TensorBoardLogger(
            save_dir=logdir,
            name="tensorboard",
            version="",
        )
    args.wandb_id = exp_logger.version if args.use_wandb else None

    train_dataset, val_dataset, test_dataset = load_datasets(args)
    persistent_workers = args.num_workers > 0
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=persistent_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
    )

    model = BGEDPMEncoderLitModule(args)
    callbacks = build_callbacks(args, logdir) if args.train else []
    trainer_kwargs = dict(
        devices="auto",
        accelerator="gpu",
        precision=args.precision,
        logger=exp_logger,
        max_epochs=args.max_epochs,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        val_check_interval=args.val_check_interval,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        limit_test_batches=args.limit_test_batches,
        enable_progress_bar=args.enable_progress_bar,
    )
    if callbacks:
        trainer_kwargs["callbacks"] = callbacks

    trainer = pl.Trainer(**trainer_kwargs)
    best_ckpt_auc = None
    if args.train:
        print('=================================================================================\n')
        print('Start training\n')
        print('=================================================================================')
        print('Comment: ', args.comment)
        print(f'Training rain LR: {args.lr}, Decay: {args.weight_decay}')
        torch.cuda.empty_cache()
        trainer.fit(model, train_loader, val_loader)
        if callbacks:
            best_ckpt_auc = callbacks[0].best_model_path or callbacks[0].last_model_path
            if best_ckpt_auc:
                print(f"[info] Best AUC checkpoint: {best_ckpt_auc}")


    if args.test:
        print('=================================================================================\n')
        print('Start testing\n')
        print('=================================================================================')
        torch.cuda.empty_cache()
        ckpt_path = best_ckpt_auc or args.checkpoint
        if not ckpt_path:
            raise ValueError("No checkpoint available for test. Enable train or set args.checkpoint.")
        print(f"[info] Testing with checkpoint: {ckpt_path}")
        trainer.test(model, test_loader, ckpt_path=ckpt_path)

    if args.use_wandb:
        wandb.finish()
    del exp_logger
    end = time.time()
    time_elapsed = end - start
    print("Total running time: {:.0f}h {:.0f}m".format(time_elapsed // 3600, (time_elapsed % 3600) // 60))


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs"
@hydra.main(config_path=str(CONFIG_PATH), config_name="BGE_DPM_enc.yaml", version_base=None)
def control(args: DictConfig):
    run(args)


if __name__ == "__main__":
    control()
