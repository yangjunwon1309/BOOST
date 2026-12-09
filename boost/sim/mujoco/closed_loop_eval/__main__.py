import argparse


def main():
    parser=argparse.ArgumentParser(description='BOOST BC v2 / GC v2 closed-loop MuJoCo evaluation')
    parser.add_argument('stage',choices=('preflight','evaluate','report'))
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=4)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.stage=='preflight':
        from .inputs import main as input_main
        import sys
        sys.argv.append('--all')
        input_main()
    elif args.stage=='evaluate':
        from .run import run
        run(args.workers,args.limit)
    else:
        from .report import build_report
        build_report()


if __name__=='__main__':
    main()
