# Reductions write their result in place (M73)

Every reduction along a dim (`sum`, `mean`, `prod`, `amax`/`amin`, `any`/`all`,
`var`/`std`, vector norms, `max`/`min`, `argmax`/`argmin`) computed its result
into a new contiguous tensor and then copied it into the output: one launch
for the reduction (more for long ones) and one for the copy, three for
`max(dim)`, whose values and indices were each copied. For small reductions
the copy was about half of the op's time.

`direct_out` (`reduce.cpp`) resizes the output and, where it is on vk, of the
reduction's accumulator dtype, contiguous and not overlapping the input,
hands it to `run_reduce` / `run_argreduce`, whose last pass writes there.
Other outputs (a float16 sum, accumulated in float32; an `out=` that is
strided or overlaps the input) still get the copy. So `x.sum(1)`,
`x.argmax(1)` and `x.max(1)` of a float32 tensor are now one launch each.

`test_reductions_write_their_result_in_place` checks the launch counts, the
values, and the strided and overlapping `out=` cases.
