import numpy as np

from match_vision.clips.soccertrack import read_players, read_positions

XML = """<data>
  <frame matchTime="0" frameNumber="251" eventPeriod="FIRST_HALF" ballStatus="ALIVE">
    <player playerId="1" loc="[0.2, 0.9]" speed="0.01"/>
    <player playerId="2" loc="[-0.1, 0.5]" speed="0.01"/>
    <ball playerId="ball" loc="[0.9, 0.5]" speed="NA"/>
  </frame>
  <frame matchTime="40" frameNumber="252" eventPeriod="FIRST_HALF" ballStatus="ALIVE">
    <player playerId="1" loc="[0.8, 0.9]" speed="0.01"/>
  </frame>
  <frame matchTime="160" frameNumber="255" eventPeriod="FIRST_HALF" ballStatus="ALIVE">
    <player playerId="1" loc="[0.6, 0.9]" speed="0.01"/>
  </frame>
  <frame matchTime="0" frameNumber="251" eventPeriod="SECOND_HALF" ballStatus="ALIVE">
    <player playerId="1" loc="[0.4, 0.9]" speed="0.01"/>
  </frame>
</data>""".splitlines()


def test_averages_players_without_the_ball_and_keeps_time():
    got = read_positions(XML, step=2)
    np.testing.assert_allclose(got["FIRST_HALF"], [0.05, np.nan, 0.6])
    np.testing.assert_allclose(got["SECOND_HALF"], [0.4])


def test_reads_places_in_metres_for_chosen_frames_only():
    got = read_players(XML, "FIRST_HALF", range(251, 254))
    np.testing.assert_allclose(got[0], [[21, 61.2], [-10.5, 34]])
    np.testing.assert_allclose(got[1], [[84, 61.2]])
    assert got[2].shape == (0, 2)  # frame 253 is not in the file
