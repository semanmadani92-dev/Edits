"""Joint positions of armor.py's knight (standing, facing -Y) and the two swords, shared by the solver and the geometry."""
HIP, KNEE, ANK = (0.105, 0.004, 0.930), (0.105, 0.0, 0.530), (0.106, 0.004, 0.090)
SHO = (0.235, 0.0, 1.470)
WAIST, NECK, PELV = (0, 0, 1.03), (0, 0.006, 1.600), (0, 0, 0.96)
UP, FORE = 0.300, 0.265
GRIP = (0.0, -0.029, -0.086)                                 # where the hilt lies in a closed gauntlet (wrist frame, right hand)
GSW = {"blade": 1.16, "grips": {-1: 0.075, 1: 0.215}}       # his greatsword
LSW = {"blade": 0.94, "grips": {-1: 0.065, 1: 0.165}}       # our longsword
