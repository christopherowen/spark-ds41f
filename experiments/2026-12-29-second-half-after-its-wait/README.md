# A test that no kernel reads the second half of a missing expert too early

An expert that is not in memory arrives from the drive in two halves. The kernels that need only the first half (w1 and w3) start as soon as it is
there, and `run_routed` waits for the second half (w2) right before the kernel that needs it. If a kernel read the second half earlier, answers would
change now and then, depending on the drive. No test covered this.

`tests/kernels/moe/test_missing_expert_arrival.py` keeps other weights in the second half until the wait. It first shows that they change the output,
then that the output is right when they are replaced in the wait. Sizes: a small one and the one of the model.

The test was written for `exp/2026-12-28-missing-experts-sooner` (`3d42e37c867`), where the first half had a wait inside `run_routed` as well. That idea
failed and was removed with its test. Here only the second half is tested, because the first is waited for before `run_routed` is called.

Only a test, no engine code. Base: `exp/2026-12-29-proven-for-candidate-91`.

## Results

dgx4, 29 December 2026, 02:44 UTC, `a5f6c038630`, image `spark-ds41f:exp-candidate-91-r12`: both sizes pass. So the kernels wait as they should.

A first run failed in the test itself: PyTorch cannot `roll` uint16, so the weights are moved as int16.

## Cluster shapes

- **Acts on:** one and two Sparks, which read experts from the drive. Three and four Sparks keep all experts in memory.
- **To test on two:** the same test; the kernels are the same.
