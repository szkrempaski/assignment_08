"""
classify.py — why did each visit happen?  **You design this one.**

Every visit gets one of the five reasons in settings.REASONS:

    on the way to work   stopped on the trip from home to work
    during work          a break from work, near work
    on the way home      stopped on the trip from work to home
    near home            near where they live (weekends, mornings off, evenings)
    other                none of these: an event, shopping, visiting a friend

Nobody told us the reasons. You decide which features matter and where the
cut-offs go, then check your rules against the survey with the scorer
(`python code/check_score.py`). Look at your results on the charts, too: if
"on the way to work" visits show up at 2 p.m., your rules are off.

The rules combine the clock (hour, weekday) with places (detour, d_work,
d_home, has_work): a commute reason needs both the right time and a shop that
is actually on the trip, and a visit that fits no place is "other".

Keep your cut-offs in named constants at the top of this file, like these, so
they are easy to find and change.
"""

import numpy as np
import pandas as pd

from .settings import (
    DURING_WORK,
    NEAR_HOME,
    ON_THE_WAY_HOME,
    ON_THE_WAY_TO_WORK,
    OTHER,
)

WORK_STARTS_BY = 9.5   # hour: weekday visits before this are the morning
WORK_ENDS_BY = 15.5       # hour: weekday visits before this are the workday
EVENING_ENDS_BY = 19.5    # hour: weekday visits before this are the commute home
MAX_DETOUR_KM = 1.5       # a shop adding less than this is "on the way"
NEAR_WORK_KM = 1.5        # a shop this close to work is "near work"
NEAR_HOME_KM = 2.0        # a shop this close to home is "near home"


def classify_visits(visits: pd.DataFrame) -> pd.DataFrame:
    """`visits` (from add_features) with a new `reason` column: one of the five
    reasons in settings.REASONS for every row.

    A new DataFrame, same rows in the same order; `visits` is not changed.

    `np.select` checks the conditions in order and gives each row the reason of
    the first one that is true, or the default ("other"). Comparisons with a
    missing distance (no Work) are False, so members without a Work can never
    get a work reason.
    """
    result = visits.copy()
    hour = result["hour"]
    workday = result["weekday"] & result["has_work"]
    on_the_way = result["detour"] < MAX_DETOUR_KM
    near_work = result["d_work"] < NEAR_WORK_KM
    near_home = result["d_home"] < NEAR_HOME_KM

    morning = workday & (hour < WORK_STARTS_BY)
    midday = workday & (hour >= WORK_STARTS_BY) & (hour < WORK_ENDS_BY)
    evening = workday & (hour >= WORK_ENDS_BY) & (hour < EVENING_ENDS_BY)

    result["reason"] = np.select(
        [
            morning & on_the_way,
            midday & near_work,
            evening & on_the_way,
            near_home,
        ],
        [ON_THE_WAY_TO_WORK, DURING_WORK, ON_THE_WAY_HOME, NEAR_HOME],
        default=OTHER,
    )
    return result
