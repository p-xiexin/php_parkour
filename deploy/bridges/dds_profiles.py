"""Shared validation for the Booster SDK's XML-configured participant."""

import os
from pathlib import Path


def has_booster_profile():
    fastdds = os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE')
    booster = os.environ.get('BOOSTER_FASTRTPS_DEFAULT_PROFILES_FILE')
    return bool(fastdds and fastdds == booster and Path(fastdds).is_file())
