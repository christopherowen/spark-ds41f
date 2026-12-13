"""Verify the TP4 host submission experiment and both prior controls."""
import re

import check_suffix_service as suffix

REV = "436e8cae489ab6284a31dd4c2c0e7ee0ab433f16"


def main():
    control = suffix.main()
    runs = suffix.compare("native", REV, "suffix", control)
    for boot in runs["nominal"]:
        assert len(boot["native"]) == len(boot["allocations"]) == 4
        for a in boot["allocations"]:
            assert a["workspace"] == 1.90 and a["kv_cache"] == 16.50
            assert abs(a["weights"] + a["workspace"] + a["kv_cache"]
                       + a["other_torch_allocated"] - a["torch_allocated"]) <= 0.03
            assert abs(a["torch_reserved"] - a["torch_allocated"]
                       - a["torch_allocator_slack"]) <= 0.02
        for launches, exchange in zip(boot["native"], boot["fired"], strict=True):
            assert len(launches) == len(exchange) == 1
            marker = re.fullmatch(r"rows=(\d+) columns=1280", launches[0])
            assert marker and 1536 <= int(marker[1]) <= 3072
            assert exchange[0].startswith(launches[0] + " ")
    print("Both boots used native submission and suffix queries on all ranks")


if __name__ == "__main__":
    main()
