
import json, os, sys, time, multiprocessing as mp
sys.path.insert(0, 'D:/ml-work/sbsim/v2/farm/dry/work')
import ev


def main():
    # spawn workers re-import this file as __mp_main__: everything that starts work stays in here
    jobs = json.load(open('D:/ml-work/sbsim/v2/farm/dry/work/jobs.json'))
    args = [('D:/ml-work/sbsim/v2/farm/dry/work/policy_mod.py', 'SubmissionPolicy', j['scenario'], j.get('steps', 8640), j.get('params', {})) for j in jobs]
    out = []
    t0 = time.time()
    with mp.get_context('spawn').Pool(1, maxtasksperchild=1) as pool:
        for j, r in zip(jobs, pool.imap(ev.run_scenario, args)):
            r['tag'] = j['tag']; r['params'] = j.get('params', {}); r['steps_req'] = j.get('steps', 8640)
            out.append(r)
            print(j['tag'], r.get('scenario'), r.get('score', r.get('error')), round(time.time() - t0), flush=True)
            json.dump(out, open('D:/ml-work/sbsim/v2/farm/dry/work/farm_results.json', 'w'), indent=1)
    print('done', round(time.time() - t0))


if __name__ == '__main__':
    main()
