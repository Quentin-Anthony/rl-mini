from torchtitan.rl._env import apply_env_defaults

apply_env_defaults()

import argparse
import asyncio
import inspect
import json
import logging
import os
import sys

from torchtitan.observability import structured_logger as sl
from torchtitan.observability.logging import init_logger

from rlmini.recipes import recipe


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    for name, param in inspect.signature(recipe).parameters.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(param.default, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=param.default)
        elif name == "task_kwargs":
            p.add_argument(flag, type=json.loads, default=None)
        else:
            kind = type(param.default) if param.default is not None else str
            p.add_argument(flag, type=kind, default=param.default)
    return vars(p.parse_args(argv))


async def main(argv=None):
    init_logger()
    config = recipe(**parse_args(argv))
    os.makedirs(config.dump_folder, exist_ok=True)
    with open(os.path.join(config.dump_folder, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=2, default=str)
    sl.init_structured_logger(source="rl_controller", output_dir=config.dump_folder, rank=0,
                              enable=config.trainer.debug.enable_structured_logging)
    controller = config.build()
    try:
        await controller.setup_async()
        await controller.run()
    finally:
        await controller.close()


if __name__ == "__main__":
    asyncio.run(main())
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
