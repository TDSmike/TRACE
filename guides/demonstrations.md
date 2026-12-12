# Reading the demonstrations

The opening film shows the mug failure trial at 30 fps. The two panels are synchronized crops of the simulator and layer-12 map. It retains all 520 frames, and the status changes at the first recorded alarm.

The [interactive page](https://tdsmike.github.io/TRACE/#demo) shows nine recorded executions across five LIBERO-10 tasks. The recordings are qualitative examples. They do not estimate a success rate. A successful trial can end before the paired failure. Its last frame stays visible for comparison.

| Task | Successes | Failures | First red alarm frame, starting at 1 |
| --- | ---: | ---: | --- |
| Mug in microwave | 1 | 1 | 391 |
| Book in caddy | 1 | 1 | 401 |
| Two moka pots | 1 | 2 | 341, 306 |
| Groceries in basket | 1 | 0 | — |
| Stove and moka pot | 1 | 0 | — |

**Layer 12** shows the mean across the eight heads. Rows are query actions and columns are key actions. **All layers** shows the 18 layers together. These visualizations play from 8 fps encodes. **Alarm & progress** shows the online score, the recorded threshold and the auxiliary progress estimate at 10 fps. The player aligns all three views by frame number and uses 10 frames per second at 1×. Playback seconds should not be used as physical execution time.

The alarm marker is the first frame with the recorded red status border. It is distinct from the onset of a physical error, which can be ambiguous. These recordings have their own operating point. The Table 1 calibration procedure and its seed-specific rules are documented in the [score archive](../reproduction/table1_pi05/README.md).

Source recordings accompany the TRACE paper. See [rights and attribution](../NOTICE.md).
