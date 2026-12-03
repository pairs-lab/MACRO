# Carton-box room (map 6)

```bash
python main.py map6 scene1
```

A 3.5 m x 3.5 m room on a 0.05 m grid (robot radius 0.14 m) with ten carton
boxes: square boxes and thin rectangular boards (0.20-0.25 m). Four boxes touch
the walls and cut the perimeter into separate stretches, so robots cross the
room through the single-lane aisles between the boxes rather than around its
border.

Five robots start near the corners and near the centre and carry out two
pick-and-place jobs each (20 tasks). Every leg crosses the middle of the room,
so the robots meet repeatedly in the central aisles.

| Method | Makespan |
|---|---|
| MARCO | 29.02 s |
| Local (Distance) | 33.76 s |
| Downstream-Priority | 33.96 s |
| Local (Delay) | 36.35 s |

MARCO resolves eight conflicts, two of them by composed clearance (two or more
robots move aside in turn) and three by letting a robot wait.
