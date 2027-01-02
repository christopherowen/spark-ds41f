# Lent slot memory comes back in parts

Base: `exp/2027-01-01-candidate-92-rust-server` at `42477fcc31f`. One variable: when and how the expert
slots get back the memory that they lent to a prompt of 4,096 tokens or more (3.3 GiB on two Sparks).

| Version | How | Result |
|---|---|---|
| until r11d | all at once, before the fourth small step | every answer after such a prompt stands still for 0.14 to 0.2 s |
| r11e | all at once, after 0.25 s without a step, or at small step 256 | no pause, but the slots that come back stay empty until the next prompt: 300- and 1,500-token prompts that follow 0.5 s later start about 0.1 s later |
| r11f | 256 MiB beside each step from the fourth on, the rest while nothing runs | the first tokens are back (300 tokens: 0.70 s, r11e 0.81), no long pause, but the steps beside it are slower: 31 tokens after prompts of 4,000, 16,000 and 40,000 tokens take 12, 14 and 17% longer than with r11e |
| r11g | the same, by one helper thread with a CPU of its own | see below |

What made r11f slow: the engine keeps the thread that runs the steps on one CPU, and a thread that it starts
inherits that. So the helper and the steps shared CPU 19, and each step waited for its part. The test below had
not shown it, because there nothing was bound to a CPU. Since r11g there is one helper, placed like the
engine's others (`pin_current_thread_for_worker_helper`).

`map_while_running.py` measures the cost on a free Spark with a stand-in for a step of 17.7 ms
(2027-01-01, dgx2, image r11e, two runs):

| 3.3 GiB in | Before the step | Beside it |
|---|---:|---:|
| 13 parts of 256 MiB | 73 to 85 ms in all | 10 to 11 ms in all |
| one part | 77 ms | 71 ms |

Freeing the same memory takes 16 to 17 ms, and PyTorch's 900 MiB another 4 to 5 ms: that still happens
at once, at the fourth small step.
