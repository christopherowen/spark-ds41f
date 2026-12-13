# Cold prefill with a 2,560-token reconstruction window

Candidate 82 at e147362dc33d3732df7cc90fe24e71ed531fc7b6, image r21.
Start with distributed decoder replay from f116a92753f. Keep 1209
idle admission timing and the r21 prefix cache guards. TP4 ring,
64 KiB, model 1017. No changes to the immutable benchmark references.

The first experiment varies the routed expert tile height and activation
fusion, testing their interaction at decoder widths. Compare unsigned
bit patterns on the same weights and workspace, with both uniform and
skewed routing. Use the fastest exact plans to inform a serving screen.
Report the failed and slower cases as well. A kernel timer cannot prove
a serving gain. Compare cold prefill at 2K, 32K and 128K, the 32K cold
and repeated prefix suite, and exact outputs against the saved 2,560
control. Use two boots for candidate comparisons. Check full throughput
and quality across workloads before accepting any change.
