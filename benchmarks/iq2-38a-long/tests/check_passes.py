"""Check the staggered copy plan for the Muse context lengths without using a GPU."""


def stripes(n, tiles, grid, tile_rows, budget, row_bytes, buffers):
    """Mirror plan_for_buffers geometry, with n and width in rows."""
    state_bytes = 8 << 20
    if budget <= state_bytes:
        return None
    room = (budget - state_bytes) // buffers
    parts = grid // tiles
    total = n // tile_rows
    if grid % tiles:
        if grid * 2 < tiles:
            return None
        width = room // (2 * row_bytes * tile_rows)
        if not width:
            return None
        tail = max(((i * total) - (((i * total + 1) * grid - 1) //
                                  (total * tiles)) * (total * tiles) // grid) % total
                   for i in range(1, tiles))
        ceil = lambda a, b: (a + b - 1) // b
        return width, ceil(total, width) + ceil(tail, width), 1

    span = room // (2 * row_bytes * parts * tile_rows)
    if span < 2:
        return None
    count = (total // parts + span - 2) // (span - 1)
    width = (total // parts + count - 1) // count
    if ((count - 1) * width >= total // parts or
            (total + parts - 1) // parts - (count - 1) * width > width):
        width += 1
        if (count - 1) * width >= total // parts or width > span:
            return None
    return width, count, parts


def test_geometry():
    plans = 0
    for n in (147712, 262144, 524288, 1048576):
        for row_bytes in (144, 272):
            for nq in (1, 2, 4, 7, 8, 16, 32, 56, 64):
                ncols = 1 if nq == 1 else 2 if nq == 2 else 4 if nq <= 4 else 8
                tiles = 4 * ((nq + ncols - 1) // ncols)
                budget = (64 if 2 * nq * n <= 32 << 20 else 32 if 2 * nq * n <= 96 << 20 else 0) << 20
                for grid in {tiles, 28, 56, 84, 112, 56 // tiles * tiles, 84 // tiles * tiles} - {0}:
                    for buffers in (1, 2):
                        res = stripes(n, tiles, grid, 64, budget, row_bytes, buffers)
                        if not res:
                            continue
                        plans += 1
                        width, count, parts = res
                        strip_bytes = width * 64 * row_bytes
                        assert (8 << 20) + buffers * 2 * parts * strip_bytes <= budget, (n, nq, grid, buffers, res)
                        if grid % tiles:
                            assert count >= (n // 64 + width - 1) // width
                            continue
                        for part in range(parts):
                            length = (part + 1) * (n // 64) // parts - part * (n // 64) // parts
                            assert 0 < length - (count - 1) * width <= width
    print(f"Validated bounds and tile coverage in {plans} staging plans.")


def test_events():
    for passes in range(2, 72):
        for time_copy, time_compute in ((1, 9), (2, 3), (3, 2), (6, 6), (9, 1)):
            main_end = consumed = 0
            copy_end = ready = time_copy
            intervals = [[(0, copy_end)], []]
            for index in range(passes):
                main_start = max(main_end, ready)
                if index + 1 < passes:
                    copy_start = max(copy_end, consumed)
                    ready = copy_end = copy_start + time_copy
                    intervals[(index + 1) % 2].append((copy_start, copy_end))
                main_end = main_start + time_compute
                intervals[index % 2].append((main_start, main_end))
                if index + 2 < passes:
                    consumed = main_end
            for intervals_in_buffer in intervals:
                for previous, next_ in zip(intervals_in_buffer, intervals_in_buffer[1:]):
                    assert previous[1] <= next_[0]
            assert main_end == time_copy + time_compute + (passes - 1)*max(time_copy, time_compute)
    print("Validated copy/compute dependency order and overlap in 350 schedules.")


def test_hybrid_fixup_owners():
    """Each split output tile must write its maximum and sum exactly once."""
    tested = 0
    for visible in (32512, 31744, 65536, 263168, 524288, 1048576):
        for width in (visible, visible - 256):
            for nq in range(1, 65):
                ncols = 1 if nq == 1 else 2 if nq == 2 else 4 if nq <= 4 else 8
                tiles = 4 * ((nq+ncols-1)//ncols)
                span = width // 64
                for native in (28, 56, 84, 112, tiles):
                    blocks = native if native > tiles else 2 * tiles
                    if blocks % tiles == 0:
                        assert blocks // tiles >= 2
                        continue
                    work = span * tiles
                    owners = []
                    for b in range(blocks):
                        start, stop = b*work//blocks, (b+1)*work//blocks
                        if start == stop or start % span == 0:
                            continue
                        if start // span == stop // span and stop % span != 0:
                            continue
                        owners.append(start // span)
                    assert owners == list(range(tiles)), (width, nq, blocks, owners)
                    tested += 1
    print(f"Checked one reduction writer per tile on {tested} nonuniform hybrid grids.")


if __name__ == "__main__":
    test_geometry()
    test_events()
    test_hybrid_fixup_owners()
