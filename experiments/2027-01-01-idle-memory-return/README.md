# Lent slot memory comes back in parts

Base: `exp/2027-01-01-candidate-92-rust-server` at `42477fcc31f`. One variable: when and how the expert
slots get back the memory that they lent to a prompt of 4,096 tokens or more (3.3 GiB on two Sparks).

| Version | How | Result |
|---|---|---|
| until r11d | all at once, before the fourth small step | every answer after such a prompt stands still for 0.14 to 0.2 s |
| r11e | all at once, after 0.25 s without a step, or at small step 256 | no pause, but the slots that come back stay empty until the next prompt: 300- and 1,500-token prompts that follow 0.5 s later start about 0.1 s later |
| r11f | 256 MiB beside each step from the fourth on, the rest while nothing runs | no speed with the engine yet: runs to follow. Cost below |

`map_while_running.py` measures the cost on a free Spark with a stand-in for a step of 17.7 ms
(2027-01-01, dgx2, image r11e, two runs):

| 3.3 GiB in | Before the step | Beside it |
|---|---:|---:|
| 13 parts of 256 MiB | 73 to 85 ms in all | 10 to 11 ms in all |
| one part | 77 ms | 71 ms |

Freeing the same memory takes 16 to 17 ms, and PyTorch's 900 MiB another 4 to 5 ms: that still happens
at once, at the fourth small step.
