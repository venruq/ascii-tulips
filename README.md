# ascii-tulips

A rotating pink tulip bouquet rendered in colored ASCII, right in your terminal.

Built with NumPy: the bouquet is a 3D point cloud that gets rotated, projected, depth-sorted, and shaded every frame, then drawn with 24-bit color escape codes.

## Requirements

- Python 3.8+
- NumPy
- A terminal with 24-bit (truecolor) support, such as Windows Terminal, iTerm2, VS Code's terminal, or most Linux terminals

## Run

```bash
pip install numpy
python tulips.py
```

Press `Ctrl+C` to quit. A larger terminal window gives more detail.

## Tweak it

Settings are at the top of `tulips.py`:

| Setting | What it does |
|---------|--------------|
| `FPS` | Target frame rate |
| `SPEED` | Rotation speed in radians per second |
| `TILT` | How far the camera looks down on the bouquet |
| `CAM` | Camera distance (perspective strength) |
| `PINKS` | Petal color palette |
| `RAMP` | Characters used for shading, dark to light |

## License

MIT
