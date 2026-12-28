# Bad Apple in 3D

Bad Apple!!, all 3:39 of it, as live 3D geometry in the game. No video is played, and nothing is drawn
over the game's picture: every moment of the film is built as a real model, which the game itself
draws, lights and shadows like anything else in its world, with the music in time.

It works with any upscaler, or with none.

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

The film pauses by itself in the game's pause menu, on loading screens and while another mod's menu
has the keys. It goes on where it was afterwards, and stops at the end.

## Views

- **In the world**: a stage standing in the game world. Walk or drive around it and look in from any
  side.
- **The film**: the same stage high above the ground, with the game's camera right in front of it, so
  that the film fills the screen.
- **Around the stage**: the game's camera circles the stage. Arrow keys turn it (while the menu is
  closed), Page Up / Page Down move closer or away.

## Good to know

- The stage has the light of the place and the hour. A lamp in front of it keeps the film visible at
  night, and shines on what is near.
- It is a model only, without collision: you can walk and drive through it.
- It is left out of the game's ray tracing, which would cost most of the frame rate: ray-traced
  reflections and bounced light do not know of it.
- The model is a new one 30 times a second, and the game is not told how it moved. Its anti-aliasing
  can leave edges in fast motion a little rough or smeared.
- Of the film's effects only the glow round the candles and the moon is there, painted on the wall behind
  them. Its blur and echoes are not.
- After a trip of more than 200 m from the stage it is set up again where you are.
- It relies on how the game keeps its models in memory, in the version of the game it was made with
  (1.0.2.1). In any other version it does not start, and the menu says so.

## How it works

The models, shape keys and cameras of the source project are baked into `assets/film.zst`, which
`src/film.rs` poses. `src/solid.rs` turns each moment into the small clusters of triangles that the
game's renderer takes. The game is asked for an ordinary prop (`src/stage.rs`), whose model is
exchanged for the film's (`src/body.rs`, `src/paint.rs`) and gets its own back when the film stops; no
file of the game is changed. `src/game.rs` has what is known of the game, `src/menu.rs` the menu and
`src/lib.rs` the mod itself. `tools/` has the scripts that baked the data from the Blender file; their
paths are those of the machine they ran on.

    cargo +1.100.1 build --release --lib     # then copy target/release/libbad_apple_3d.so here

## Credits

The 3D recreation is **Bad Apple!! in 3D** v8 by Shawn-Hwang:
<https://github.com/Shawn-Hwang/Bad-Apple-3D>. The models, animation and cameras are that
project's work; it states no licence, so if the author wants to take this down, please contact the developer.

An unofficial Touhou Project fan work. The original video, its soundtrack and the characters belong
to their owners, and no licence for them is offered here.

## PortWatch verification

portwatch-verify-ru6qxcawtgy5
