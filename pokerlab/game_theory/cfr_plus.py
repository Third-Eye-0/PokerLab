"""CFR+ (Tammelin, 2014): regrets floored at zero after each update, alternating updates
and an average in which iteration t has weight t."""

from pokerlab.game_theory.cfr import Variant

CFR_PLUS = Variant("CFR+", alternating=True, floor=True, linear=True)
