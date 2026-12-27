# Decision

At 130k the change passed its trial: alone it makes the prompt 3.7% faster, with boots of one arm at most 0.7% apart and the same answers. We called that settled and take it back. In our production one check showed 0.7%, less than any pair of boots in the trials, and we do not know why.

At 29k and 32k there is no verdict. The first trial spread too much at 32k (0.87% against our limit of 0.71%, pooled over both arms), and its slowest B boot was not faster than its fastest A boot. The second trial shows 3.1% and 3.4%, but before it we had decided that only 130k would count.

We ran it in production for five minutes on 2026-12-27 and took it out again. We would not run it again on these numbers. What is missing is a trial with more texts and with the speed of the streams, which the trials did not measure for this change alone.
