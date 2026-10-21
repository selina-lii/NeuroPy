"""Jitter every best/good pair of test2; rerun to resume after a kill."""
from neuropy.analyses.jitter_batch import run_resumable
from neuropy.analyses.ms_connectivity import open_project

if __name__ == '__main__':
    nd, cd, sd = open_project('test2')
    print(run_resumable(cd, sd, ['best', 'good'], njitter=1000), 'pair results stored')
