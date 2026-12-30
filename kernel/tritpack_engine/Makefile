.PHONY: test kernel bench
test:
	python3 -m unittest discover -s tests -v

kernel:
	cc -std=c11 -O2 -Wall -Wextra -c kernel/tritpack_pure_dist.c -o /tmp/tritpack_pure_dist.o
	cc -std=c11 -O2 -Wall -Wextra -c kernel/star_trit_kernel.c -o /tmp/star_trit_kernel.o
	cc -std=c11 -O2 -Wall -Wextra -c kernel/dual_parity_dim64.c -o /tmp/dual_parity_dim64.o
	@echo "C11 kernel compiles clean"

bench:
	python3 -m tritpack bench
