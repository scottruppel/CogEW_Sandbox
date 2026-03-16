"""
Find two jammer positions such that from aircraft_1 bearing separation is in
[sep1_lo, sep1_hi] deg (e.g. 10-15 deg, unresolvable as one null but two nulls help)
and from aircraft_2 separation is >= sep2_min deg.
"""
import math
import random

def main():
    random.seed(42)
    ac1 = (-15000, 15000)
    hdg1 = math.radians(135)
    ac2 = (15000, -15000)
    hdg2 = math.radians(315)

    def tb(ac, hdg, pt):
        de, dn = pt[0] - ac[0], pt[1] - ac[1]
        az = math.atan2(de, dn)
        th = (az - hdg + math.pi) % (2 * math.pi) - math.pi
        return th

    def angdiff(a, b):
        return abs((a - b + math.pi) % (2 * math.pi) - math.pi)

    sep1_lo, sep1_hi = math.radians(10), math.radians(15)
    sep2_min = math.radians(50)
    best = None
    for _ in range(300000):
        x1 = random.uniform(-15000, 15000)
        y1 = random.uniform(-15000, 15000)
        x2 = x1 + random.uniform(-5000, 5000)
        y2 = y1 + random.uniform(-5000, 5000)
        p1, p2 = (x1, y1), (x2, y2)
        t11, t12 = tb(ac1, hdg1, p1), tb(ac1, hdg1, p2)
        if abs(t11) > math.pi/2 or abs(t12) > math.pi/2:
            continue
        s1 = angdiff(t11, t12)
        if not (sep1_lo <= s1 <= sep1_hi):
            continue
        t21, t22 = tb(ac2, hdg2, p1), tb(ac2, hdg2, p2)
        if abs(t21) > math.pi/2 or abs(t22) > math.pi/2:
            continue
        s2 = angdiff(t21, t22)
        if s2 < sep2_min:
            continue
        score = (abs(s1 - math.radians(12.5)), -s2)
        if best is None or score < best[0]:
            best = (score, (s1, s2, p1, p2, t11, t12, t21, t22))

    if best is None:
        print("No solution found")
        return
    s1, s2, p1, p2, t11, t12, t21, t22 = best[1]
    print("sep1_deg", math.degrees(s1), "sep2_deg", math.degrees(s2))
    print("J1a position_enu:", [round(p1[0], 1), round(p1[1], 1), 0])
    print("J1b position_enu:", [round(p2[0], 1), round(p2[1], 1), 0])
    print("AC1 bearings deg:", math.degrees(t11), math.degrees(t12))
    print("AC2 bearings deg:", math.degrees(t21), math.degrees(t22))

if __name__ == "__main__":
    main()
