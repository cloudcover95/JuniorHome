# Land vs Sea step bench

Host: this machine. Not M4. 200_000 steps. Bit-exact pose after 600 turning steps (dx=0, dz=0).

| Case | Base steps/s | Fast steps/s | Speedup |
|------|--------------|--------------|---------|
| land straight | 594779 | 755896 | 1.27x |
| land turn | 581911 | 587837 | 1.01x |
| sea straight | 474566 | 523825 | 1.10x |
| sea turn | 462395 | 448741 | 0.97x |

Win is held steer. Turning is a wash. Sea is heavier because of quadratic drag and the buoyancy spring, not because it leaves the CPU.

Modules: `juniorland.fast_touring.FastTouring`, `juniorsea.fast_seacraft.FastSeaCraft`.
