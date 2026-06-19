from __future__ import annotations

from swift.plugin.callback import extra_callbacks as swift_extra_callbacks

from mlm.train.stage_switch_cb import StageSwitchCallback


swift_extra_callbacks.append(StageSwitchCallback.from_env())
