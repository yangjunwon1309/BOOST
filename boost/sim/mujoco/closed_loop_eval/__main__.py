import argparse


def main():
    parser=argparse.ArgumentParser(description='BOOST BC v2 / GC v2 closed-loop MuJoCo evaluation')
    parser.add_argument('stage',choices=('preflight','contact-check','evaluate','report'))
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=4)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--contact',choices=('v0','soft'),default='v0')
    parser.add_argument('--seconds',type=float,default=2.0)
    args=parser.parse_args()
    if args.stage=='preflight':
        from .inputs import main as input_main
        import sys
        sys.argv.append('--all')
        input_main()
    elif args.stage=='evaluate':
        from .run import run
        run(args.workers,args.limit,args.contact)
    elif args.stage=='contact-check':
        from .contact_check import main as contact_main
        contact_main(args.contact,args.seconds)
    else:
        from .report import build_report
        build_report()


if __name__=='__main__':
    main()
