# Bad Apple in 3D

Bad Apple!!, all 3:39 of it, as live 3D geometry in the game. No video is played: every frame the
mod poses the models and draws them on the graphics card, with the music in time. The stage in the
world is drawn into the game's own frame, so the game's light, people and cars go with it.

By nullishcat.

## The menu (F6)

Nothing runs until you start it: press **F6**, then Enter on **Play**. Arrow keys and Enter work the
menu, F6 or Esc closes it. On a controller it is the d-pad, A and B. The key can be changed, and a
controller button added, in PengVIn's settings for the mod.

| Row | Does |
| --- | --- |
| Play / Pause / Resume | Starts or halts the film and its music |
| Start again, Stop | From the beginning; or away with it until the next Play |
| View | See below |
| Put the stage here | Sets the stage up in front of the camera |
| Stage size | 6, 12 or 24 m wide |
| Music | On or off |
| Resolution | 720, 1080 or 1440 lines, for the two full-screen views |

The film pauses and hides by itself in the game's pause menu, on loading screens and while another
mod's menu has the keys. It goes on where it was afterwards, and stops at the end.

## Views

- **In the world**: a stage standing in the game world, lit by its sun and moon, with a shadow on the
  ground. Walk or drive around it and look in from any side.
- **The film**: the film as it was shot, full screen: silhouettes, echoes, glow and all.
- **Around the stage**: the stage alone, full screen, with the camera circling it. Arrow keys turn
  it (while the menu is closed), Page Up / Page Down move closer or away.

## Good to know

- The stage is part of the world **as long as FSR, DLSS or XeSS is on** in PengVIn's settings: only
  then does PengVIn let mods draw into the game's frame. With `upscaler` at `off` or `title` (which is
  PengVIn's default) the stage is not shown: the film waits, and the menu says why. The two
  full-screen views work without an upscaler.
- **Stage over the picture**, off by default in PengVIn's settings for the mod, draws the stage anyway
  where it cannot stand inside the world: unlit, and in front of everything.
- It is drawn after the game's own lighting: the stage throws a shadow on the world, but the world
  throws none on the stage, lamps and headlights do not reach it, and mirrors and water do not show
  it. You can walk through it. At night it is as dark as what is around it.
- In the pause menu the film stops, but the game's blurred still behind the menu shows the stage.
- Where the game keeps a frame's camera is known for the version of the game this was made with. After
  a game update the mod checks what it finds, and does not show the stage if it does not fit.
- After a trip of more than 200 m from the stage it is set up again where you are.
- The game's frame rate matters most. With `upscaler = "off"` the game draws its full output size
  (up to 4K) and `render_scale` does nothing; `upscaler = "title"` makes it count.
- It needs a Vulkan 1.3 card.

## How it works

The models, shape keys, cameras and per-frame effects of the source project are baked into
`assets/film.zst`. `src/film.rs` poses them. `src/inside.rs` draws the stage in the world: before
the game's frame is upscaled, on the game's own device, with that frame's camera and jitter, against
its depth and with motion vectors. `src/gpu.rs` draws the full-screen views on a Vulkan device of the
mod's own, `src/view.rs` has the cameras, `src/menu.rs` the menu and `src/lib.rs` the mod itself. `tools/` has the scripts that baked the
data from the Blender file; their paths are those of the machine they ran on.

    cargo +1.100.1 build --release --lib     # then copy target/release/libbad_apple_3d.so here
    shaders/build.sh                         # only after changing a shader

## Credits

The 3D recreation is **Bad Apple!! in 3D** v8 by Shawn-Hwang:
<https://github.com/Shawn-Hwang/Bad-Apple-3D>. The models, animation and cameras are that
project's work; it states no licence, so if the author wants to take this down, please contact the developer.

An unofficial Touhou Project fan work. The original video, its soundtrack and the characters belong
to their owners, and no licence for them is offered here.

## PortWatch verification

portwatch-verify-ru6qxcawtgy5
