# Panggang

Add-on Blender untuk bake texture map sekali klik. Butuh Blender 4.2 atau lebih baru.

## Fitur
- Map: BaseColor, Emission, AO, ID, Curvature, Position, Thickness, Normal
- Bake per material (default) atau dari objek terpilih, termasuk High to Low
- Padding: Dilation Infinite, Diffusion, Transparent, Default Color, atau Off
- AO per objek (Same Object Only) dengan denoise
- ID dari Material, Vertex Color, Mesh / Object, atau Loose Parts
- Bake di background, bisa dibatalkan dengan Esc
- Auto Save PNG, Clean Up Old Bakes, dan Delete Unused Bakes

## Instalasi
1. Download `panggang-1.9.0.zip` dari halaman Releases. Jangan di-extract.
2. Di Blender: **Edit > Preferences > Get Extensions**, buka menu panah di kanan atas, pilih **Install from Disk**.
3. Kalau pernah install versi file `.py`, uninstall dulu.

## Cara pakai
1. Pastikan mesh punya UV, lalu simpan file .blend.
2. Buka **3D View > N > Panggang** (Object Mode).
3. Pilih map dan ukuran, lalu klik **Bake**.

Hasilnya bernama `Material_Map`, contoh `FACE_AO`. Folder default: `//textures`.

## Catatan
- **Fake User** dan **Auto Save** default-nya mati. Gambar yang tidak dipakai akan hilang saat file dibuka ulang.
- Default Samples 512. Turunkan kalau bake terlalu lama.
- **Delete Unused Bakes** juga menghapus bake terbaru yang belum tersambung ke material.

## Build
Zip isi folder `panggang/` (file-nya langsung di root zip).

## Lisensi
GPL-3.0-or-later. Copyright (C) 2026 fthn3d.
