// Print the intermediate results of bwa mem 0.7.19, stage by stage, so that
// each cubwa stage can be compared with bwa itself.
//
// It includes bwamem.c to reach its static functions; build it with
// tests/oracle/build.sh, against the objects of .ref/bwa without bwamem.o.
//
// Usage: stages <stage> <index prefix> <reads.fq[.gz]>
//   intv   the SA intervals of mem_collect_intv, sorted as bwa sorts them:
//          read, qbeg, qend, x0, x1, x2
//   chain  the chains of mem_chain, in bwa's order, one line per seed:
//          read, chain, rid, pos, is_alt, frac_rep (hex float), seed, rbeg, qbeg, len, score
//   flt    the chains left by mem_chain_flt and mem_flt_chained_seeds, in bwa's order: as chain,
//          then the chain weight and kept
//   aln    the alignment regions of mem_chain2aln over all chains, before mem_sort_dedup_patch:
//          read, region, rb, re, qb, qe, rid, score, truesc, w, seedcov, seedlen0, frac_rep (hex float)
//   reg    the regions of mem_align1_core (after mem_sort_dedup_patch and ALT marking): as aln, then
//          sub, csub, n_comp, is_alt
//   pri    as reg, after mem_mark_primary_se (single-end ids): then sub_n, secondary, secondary_all, and
//          mem_approx_mapq_se
//   pestat the insert size statistics of each batch of read pairs (mem_pestat; a second FASTQ file):
//          batch, orientation, failed, low, high, avg, std (hex floats)

#include <time.h>
#include <zlib.h>
#include "bwamem.c"
#include "kseq.h"
KSEQ_DECLARE(gzFile)

static double t_stage;  // CPU seconds in the stage itself, printed to stderr

static double now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void stage_intv(const mem_opt_t *opt, const bwaidx_t *idx, bseq1_t *seqs, int n, long long offset)
{
	smem_aux_t *a = smem_aux_init();
	for (int r = 0; r < n; ++r) {
		uint8_t *s = (uint8_t *)seqs[r].seq;
		for (int i = 0; i < seqs[r].l_seq; ++i)
			s[i] = s[i] < 4 ? s[i] : nst_nt4_table[(int)s[i]];
		double t = now();
		mem_collect_intv(opt, idx->bwt, seqs[r].l_seq, s, a);
		t_stage += now() - t;
		for (size_t i = 0; i < a->mem.n; ++i) {
			bwtintv_t *p = &a->mem.a[i];
			printf("%lld\t%u\t%u\t%llu\t%llu\t%llu\n", offset + r, (uint32_t)(p->info >> 32), (uint32_t)p->info,
			       (unsigned long long)p->x[0], (unsigned long long)p->x[1], (unsigned long long)p->x[2]);
		}
	}
	smem_aux_destroy(a);
}

static void stage_chain(const mem_opt_t *opt, const bwaidx_t *idx, bseq1_t *seqs, int n, long long offset, int flt)
{
	for (int r = 0; r < n; ++r) {
		uint8_t *s = (uint8_t *)seqs[r].seq;
		for (int i = 0; i < seqs[r].l_seq; ++i)
			s[i] = s[i] < 4 ? s[i] : nst_nt4_table[(int)s[i]];
		double t = now();
		mem_chain_v chn = mem_chain(opt, idx->bwt, idx->bns, seqs[r].l_seq, s, 0);
		if (flt) {
			chn.n = mem_chain_flt(opt, chn.n, chn.a);
			mem_flt_chained_seeds(opt, idx->bns, idx->pac, seqs[r].l_seq, s, chn.n, chn.a);
		}
		t_stage += now() - t;
		for (size_t i = 0; i < chn.n; ++i) {
			mem_chain_t *c = &chn.a[i];
			for (int j = 0; j < c->n; ++j) {
				mem_seed_t *d = &c->seeds[j];
				printf("%lld\t%zu\t%d\t%lld\t%d\t%a\t%d\t%lld\t%d\t%d\t%d", offset + r, i, c->rid, (long long)c->pos,
				       c->is_alt, c->frac_rep, j, (long long)d->rbeg, d->qbeg, d->len, d->score);
				if (flt) printf("\t%d\t%d", (int)c->w, (int)c->kept);
				putchar('\n');
			}
			free(c->seeds);
		}
		free(chn.a);
	}
}

static void stage_aln(const mem_opt_t *opt, const bwaidx_t *idx, bseq1_t *seqs, int n, long long offset, int reg)
{
	int pri = reg == 2;
	for (int r = 0; r < n; ++r) {
		uint8_t *s = (uint8_t *)seqs[r].seq;
		int l = seqs[r].l_seq;
		for (int i = 0; i < l; ++i)
			s[i] = s[i] < 4 ? s[i] : nst_nt4_table[(int)s[i]];
		mem_chain_v chn = mem_chain(opt, idx->bwt, idx->bns, l, s, 0);
		chn.n = mem_chain_flt(opt, chn.n, chn.a);
		mem_flt_chained_seeds(opt, idx->bns, idx->pac, l, s, chn.n, chn.a);
		mem_alnreg_v regs;
		kv_init(regs);
		double t = now();
		for (size_t i = 0; i < chn.n; ++i) {
			mem_chain2aln(opt, idx->bns, idx->pac, l, s, &chn.a[i], &regs);
			free(chn.a[i].seeds);
		}
		free(chn.a);
		if (reg) {
			regs.n = mem_sort_dedup_patch(opt, idx->bns, idx->pac, s, regs.n, regs.a);
			for (size_t i = 0; i < regs.n; ++i)
				if (regs.a[i].rid >= 0 && idx->bns->anns[regs.a[i].rid].is_alt) regs.a[i].is_alt = 1;
			if (pri) mem_mark_primary_se(opt, regs.n, regs.a, offset + r);
		}
		t_stage += now() - t;
		for (size_t i = 0; i < regs.n; ++i) {
			mem_alnreg_t *p = &regs.a[i];
			printf("%lld\t%zu\t%lld\t%lld\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%a", offset + r, i, (long long)p->rb,
			       (long long)p->re, p->qb, p->qe, p->rid, p->score, p->truesc, p->w, p->seedcov, p->seedlen0, p->frac_rep);
			if (reg) printf("\t%d\t%d\t%d\t%d", p->sub, p->csub, p->n_comp, p->is_alt);
			if (pri) printf("\t%d\t%d\t%d\t%d", p->sub_n, p->secondary, p->secondary_all, mem_approx_mapq_se(opt, p));
			putchar('\n');
		}
		free(regs.a);
	}
}

static void stage_pestat(const mem_opt_t *opt, const bwaidx_t *idx, bseq1_t *seqs, int n, long long batch)
{
	mem_alnreg_v *regs = malloc(n * sizeof(mem_alnreg_v));
	for (int r = 0; r < n; ++r)
		regs[r] = mem_align1_core(opt, idx->bwt, idx->bns, idx->pac, seqs[r].l_seq, seqs[r].seq, 0);
	mem_pestat_t pes[4];
	mem_pestat(opt, idx->bns->l_pac, n, regs, pes);
	for (int d = 0; d < 4; ++d)
		printf("%lld\t%d\t%d\t%d\t%d\t%a\t%a\n", batch, d, pes[d].failed, pes[d].low, pes[d].high, pes[d].avg, pes[d].std);
	for (int r = 0; r < n; ++r) free(regs[r].a);
	free(regs);
}

int main(int argc, char *argv[])
{
	if (argc < 4) {
		fprintf(stderr, "Usage: stages <intv|chain|flt|aln|reg|pri|pestat> <index prefix> <reads.fq[.gz]> [reads2.fq[.gz]]\n");
		return 1;
	}
	mem_opt_t *opt = mem_opt_init();
	bwaidx_t *idx = bwa_idx_load(argv[2], BWA_IDX_ALL);
	if (idx == 0) return 1;
	gzFile fp = gzopen(argv[3], "r");
	kseq_t *ks = kseq_init(fp);
	gzFile fp2 = argc > 4 ? gzopen(argv[4], "r") : 0;
	kseq_t *ks2 = fp2 ? kseq_init(fp2) : 0;
	long long offset = 0, batch = 0;
	int n;
	bseq1_t *seqs;
	while ((seqs = bseq_read(opt->chunk_size, &n, ks, ks2)) != 0) {
		if (strcmp(argv[1], "intv") == 0) stage_intv(opt, idx, seqs, n, offset);
		else if (strcmp(argv[1], "chain") == 0) stage_chain(opt, idx, seqs, n, offset, 0);
		else if (strcmp(argv[1], "flt") == 0) stage_chain(opt, idx, seqs, n, offset, 1);
		else if (strcmp(argv[1], "aln") == 0) stage_aln(opt, idx, seqs, n, offset, 0);
		else if (strcmp(argv[1], "reg") == 0) stage_aln(opt, idx, seqs, n, offset, 1);
		else if (strcmp(argv[1], "pri") == 0) stage_aln(opt, idx, seqs, n, offset, 2);
		else if (strcmp(argv[1], "pestat") == 0) { opt->flag |= MEM_F_PE; stage_pestat(opt, idx, seqs, n, batch); }
		else {
			fprintf(stderr, "unknown stage %s\n", argv[1]);
			return 1;
		}
		for (int i = 0; i < n; ++i) {
			free(seqs[i].name); free(seqs[i].comment); free(seqs[i].seq); free(seqs[i].qual);
		}
		free(seqs);
		offset += n;
		++batch;
	}
	fprintf(stderr, "stage %s: %lld reads, %.3f s on one thread\n", argv[1], offset, t_stage);
	kseq_destroy(ks);
	gzclose(fp);
	bwa_idx_destroy(idx);
	free(opt);
	return 0;
}
