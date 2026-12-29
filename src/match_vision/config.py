"""The settings a user may change: defined here once, with their type, limits and usual value.

A YAML file changes the ones it names, and an option on the command line wins over the file.
    configs/default.yaml   all of them, with the usual values
    configs/city.yaml      only what is different for one video
The server has no command line of its own: it reads the file named in the variable MATCH_VISION_CONFIG.

Numbers that were fitted by measuring, like those of the offside check, are not here: with
another value the measured results no longer hold.
"""
import argparse
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args, get_origin

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

MODEL = "models/yolo11n.pt"


class Section(BaseModel):
    # forbid: a misspelled name must stop the program, not leave the usual value in place unseen.
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Counting(Section):
    """Vehicles that cross a line."""
    model: str = Field(MODEL, description="weights of the detector")
    conf: float = Field(0.3, gt=0, lt=1, description="least confidence of a vehicle")
    imgsz: int = Field(640, ge=32, le=8192, description="size of the picture for the model; larger finds far vehicles")
    precision: Literal[16, 32] = Field(32, description="bits, on a GPU")
    width: int = Field(1280, ge=64, le=8192, description="frames are resized to this width first")
    line: tuple[float, float, float, float] = Field(
        (0, 0.6, 1, 0.6), description="X1 Y1 X2 Y2, as fractions of the frame")

    @model_validator(mode="after")
    def check_line(self) -> "Counting":
        if not all(0 <= v <= 1 for v in self.line):
            raise ValueError("line: the numbers are fractions of the frame, from 0 to 1")
        if self.line[:2] == self.line[2:]:
            raise ValueError("line: needs two different points")
        return self


class Players(Section):
    """Players in the panorama of a match."""
    model: str = Field(MODEL, description="weights of the detector")
    imgsz: int = Field(4096, ge=32, le=8192, description="largest size of the picture for the model")
    conf: float = Field(0.25, ge=0.1, lt=1, description="least confidence of a player")  # 0.1: players.LEAST


class Attacks(Section):
    """When a match has an attack."""
    share: float = Field(0.14, gt=0, lt=1, description="part of the match that counts as attack; more gives more clips")


class Settings(Section):
    counting: Counting = Counting()
    players: Players = Players()
    attacks: Attacks = Attacks()


USUAL = Settings()


def explain(error: ValidationError) -> str:
    return "; ".join(": ".join(filter(None, (".".join(map(str, e["loc"])), e["msg"]))) for e in error.errors())


def load(path: str | Path | None) -> Settings:
    """The settings of a YAML file; what it does not name keeps the usual value."""
    if path is None:
        return USUAL
    try:
        found = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        if isinstance(found, dict):  # "counting:" with nothing under it
            found = {k: {} if v is None else v for k, v in found.items()}
        return Settings.model_validate({} if found is None else found)
    except ValidationError as error:
        raise ValueError(f"{path}: {explain(error)}") from None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read the settings: {error}") from None


@lru_cache(1)
def current() -> Settings:
    """The settings of the server, read once."""
    return load(os.environ.get("MATCH_VISION_CONFIG") or None)


def value(text: str) -> object:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        raise ValueError(text) from None  # argparse then names the option


def parse[S: Section](parser: argparse.ArgumentParser, section: type[S],
                      only: tuple[str, ...] | None = None) -> tuple[argparse.Namespace, S]:
    """Add --config and one option for each setting of `section` (or for `only` some), and read them.

    The settings in use are also put in the arguments, for tools/record.py to write down.
    """
    parser.add_argument("--config", type=Path, metavar="FILE", help="YAML file with settings, see configs/")
    names = only or tuple(section.model_fields)
    for name in names:
        field = section.model_fields[name]
        many = len(get_args(field.annotation)) if get_origin(field.annotation) is tuple else None
        usual = " ".join(f"{v:g}" for v in field.default) if many else field.default
        # SUPPRESS: only what was typed is in the arguments, so that it can win over the file.
        parser.add_argument(f"--{name}", nargs=many, default=argparse.SUPPRESS, metavar=name.upper(),
                            type=str if field.annotation is str else value,
                            help=f"{field.description} (usual: {usual})")
    args = parser.parse_args()
    try:
        chosen = getattr(load(args.config), section.__name__.lower()).model_dump()
        settings = section.model_validate(chosen | {n: getattr(args, n) for n in names if hasattr(args, n)})
    except ValidationError as error:
        parser.error(explain(error))
    except ValueError as error:
        parser.error(str(error))
    for name in names:
        setattr(args, name, getattr(settings, name))
    return args, settings
