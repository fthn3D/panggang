# Panggang

A one-click Blender add-on for baking texture maps. Requires Blender 4.2 or later.

## Features

* Maps: BaseColor, Emission, AO, ID, Curvature, Position, Thickness, Normal
* Bake per material (default) or from selected objects, including High to Low
* Padding: Dilation Infinite, Diffusion, Transparent, Default Color, or Off
* Per-object AO (Same Object Only) with denoise
* ID from Material, Vertex Color, Mesh / Object, or Loose Parts
* Background baking, cancelable with Esc
* Auto Save PNG, Clean Up Old Bakes, and Delete Unused Bakes

## Installation

1. Download `panggang-1.9.0.zip` from the Releases page. Do not extract it.
2. In Blender: **Edit > Preferences > Get Extensions**, open the dropdown arrow in the top-right corner, and select **Install from Disk**.
3. If you previously installed the `.py` file version, uninstall it first.

## Usage

1. Make sure your mesh has UVs, then save the `.blend` file.
2. Open **3D View > N > Panggang** (Object Mode).
3. Choose the maps and resolution, then click **Bake**.

Output images are named `Material_Map`, e.g., `FACE_AO`. Default folder: `//textures`.

## Notes

* **Fake User** and **Auto Save** are off by default. Unused images will be lost when the file is reopened.
* Default Samples is 512. Lower it if baking takes too long.
* **Delete Unused Bakes** also removes recent bakes that are not yet connected to a material.

## Build

Zip the contents of the `panggang/` folder (files placed directly at the root of the zip).

## License

GPL-3.0-or-later. Copyright (C) 2026 fthn3d.
