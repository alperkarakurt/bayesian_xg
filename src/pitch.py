"""Draw the attacking half of a StatsBomb pitch, goal at the top.

Shared by the EDA heatmap and the scout-report shot maps. The plot's
horizontal axis is StatsBomb y (0-80, across the pitch) and its vertical axis
is StatsBomb x (60-120, towards goal), so a shot at (x, y) is drawn at (y, x).
"""

from matplotlib.patches import Arc, Rectangle

LINE_COLOR = "#c2c2c2"  # recessive: the pitch is context, the shots are the data
GOAL_COLOR = "#191919"


def draw_half_pitch(ax, line_color=LINE_COLOR):
    lw = 1.0
    # Touchlines, goal line and halfway line.
    ax.add_patch(Rectangle((0, 60), 80, 60, fill=False, ec=line_color, lw=lw))
    # Penalty area (18 deep, 44 wide) and six-yard box (6 deep, 20 wide).
    ax.add_patch(Rectangle((18, 102), 44, 18, fill=False, ec=line_color, lw=lw))
    ax.add_patch(Rectangle((30, 114), 20, 6, fill=False, ec=line_color, lw=lw))
    # Penalty spot and the arc of radius 10 around it, outside the box only.
    ax.plot(40, 108, "o", color=line_color, ms=2)
    ax.add_patch(Arc((40, 108), 20, 20, theta1=217, theta2=323, ec=line_color, lw=lw))
    # Centre circle half and the goal mouth (posts at y = 36 and 44).
    ax.add_patch(Arc((40, 60), 20, 20, theta1=0, theta2=180, ec=line_color, lw=lw))
    ax.plot([36, 44], [120, 120], color=GOAL_COLOR, lw=3, solid_capstyle="butt")

    ax.set_xlim(-1, 81)
    ax.set_ylim(59, 121.5)
    ax.set_aspect("equal")
    ax.axis("off")
