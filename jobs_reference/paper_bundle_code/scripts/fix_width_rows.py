import pathlib
p = pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/width_sweep.py')
s = p.read_text()
s = s.replace(
    '    ap.add_argument("--max-rows", type=int, default=4878)',
    '    ap.add_argument("--max-rows", type=int, default=0,\n'
    '                    help="0 means ALL 12,058 analysis rows, which is the canonical cohort "\n'
    '                         "for a panel-only quantity. The old default of 4878 is what made "\n'
    '                         "this sweep report a crossing of 42 against gcca_spectrum\'s 38: "\n'
    '                         "same cache, same convention, different cohort.")')
s = s.replace(
    '    rows = np.arange(int(keep.sum()))[:args.max_rows]',
    '    # A plain [:args.max_rows] would slice to EMPTY when max-rows is 0, which is why the\n'
    '    # sentinel is handled rather than passed through.\n'
    '    rows = (np.arange(int(keep.sum())) if not args.max_rows\n'
    '            else np.arange(int(keep.sum()))[:args.max_rows])')
p.write_text(s)
import ast; ast.parse(s)
print('width_sweep: 0 now means all 12,058; default changed from 4878 to 0')
