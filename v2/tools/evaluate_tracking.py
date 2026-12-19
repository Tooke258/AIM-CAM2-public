"""Evaluate observations, state availability, errors and recovery separately."""
import math


def describe(values):
    values = sorted(values)
    if not values:
        return None
    n = len(values)
    return dict(n=n, mean=sum(values)/n, rmse=math.sqrt(sum(v*v for v in values)/n),
                p50=values[int(.5*(n-1))], p95=values[int(.95*(n-1))],
                p99=values[int(.99*(n-1))], max=values[-1])


def ratio(n, d):
    return n/d if d else None


def evaluate(rows, truth, threshold=1., warmup=30):
    if len(rows) != len(truth):
        raise ValueError('truth and track frame counts differ')
    accepted_errors, output_errors, valid_errors = [], [], []
    velocity_errors, acceleration_errors, heading_errors, predictions = [], [], [], []
    visible = accepted_visible = accurate_visible = valid_accurate = false_updates = hidden = hidden_updates = 0
    run = longest_run = 0
    groups = {}
    recoveries = []
    state_recoveries = []
    sigma_ratios = []
    awaiting = None
    awaiting_state = None
    for i, (r, g) in enumerate(zip(rows, truth)):
        if int(r['frame']) != int(g['frame']):
            raise ValueError('truth frame index mismatch')
        # Fixtures provide independent truth at exactly the selected reference time.
        if abs(float(r['time_s'])-float(g['time_s'])) > 1e-6:
            raise ValueError('truth timestamp mismatch; evaluation must not silently compare different times')
        error = math.hypot(float(r['center_x'])-float(g['x']), float(r['center_y'])-float(g['y']))
        observed, valid, seen = r['accepted']=='1', r['prediction_valid']=='1', g['visible']=='1'
        accurate = error <= threshold
        output_errors.append(error)
        if observed:
            accepted_errors.append(error)
            false_updates += not accurate
            sigma=float(r.get('posterior_major_sigma','nan'))
            if i>=warmup and math.isfinite(sigma) and sigma>0:
                sigma_ratios.append(error/sigma)
        if valid:
            valid_errors.append(error)
            valid_accurate += accurate
        if seen:
            visible += 1
            accepted_visible += observed
            accurate_visible += observed and accurate
        else:
            hidden += 1
            hidden_updates += observed
        arc = str(int(float(g['arc_degrees'])))
        group = groups.setdefault(arc, dict(frames=0, accepted=0, accurate_accepted=0, errors=[]))
        group['frames'] += 1
        group['accepted'] += observed
        group['accurate_accepted'] += observed and accurate
        if observed:
            group['errors'].append(error)
        run = 0 if seen and observed and accurate else run+1
        longest_run = max(longest_run, run)
        if i and seen and truth[i-1]['visible']=='0':
            awaiting = (i, float(g['time_s']))
            awaiting_state = (i, float(g['time_s']))
        if awaiting is not None and seen and observed and accurate:
            start, start_time = awaiting
            recoveries.append(dict(start_frame=start, recovered_frame=i, delay_frames=i-start,
                                   delay_s=float(g['time_s'])-start_time))
            awaiting = None
        if awaiting_state is not None and seen and valid and accurate:
            start,start_time=awaiting_state
            state_recoveries.append(dict(start_frame=start,recovered_frame=i,delay_frames=i-start,
                                         delay_s=float(g['time_s'])-start_time))
            awaiting_state=None
        if i >= warmup and valid and g['derivative_valid']=='1':
            vx, vy = float(r['vx_px_s']), float(r['vy_px_s'])
            gvx, gvy = float(g['vx']), float(g['vy'])
            velocity_errors.append(math.hypot(vx-gvx, vy-gvy))
            acceleration_errors.append(math.hypot(float(r['ax_px_s2'])-float(g['ax']), float(r['ay_px_s2'])-float(g['ay'])))
            if math.hypot(gvx,gvy) >= 10 and math.hypot(vx,vy) >= 10:
                heading_errors.append(abs(math.degrees(math.atan2(vx*gvy-vy*gvx, vx*gvx+vy*gvy))))
        # The next position remains defined at an instantaneous velocity discontinuity.
        # Do not discard that difficult prediction merely because derivative truth is undefined.
        if i>=warmup and valid and abs(float(r['prediction_time_s'])-float(g['time_s'])-1/30)<1e-6:
            predictions.append(math.hypot(float(r['next_x'])-float(g['next_x']), float(r['next_y'])-float(g['next_y'])))
    if awaiting is not None:
        recoveries.append(dict(start_frame=awaiting[0], recovered_frame=None, delay_frames=None, delay_s=None))
    if awaiting_state is not None:
        state_recoveries.append(dict(start_frame=awaiting_state[0],recovered_frame=None,delay_frames=None,delay_s=None))
    for group in groups.values():
        group['accepted_position_error_px'] = describe(group.pop('errors'))
        group['observation_rate'] = ratio(group['accepted'],group['frames'])
        group['accurate_observation_rate'] = ratio(group['accurate_accepted'],group['frames'])
    # A step/impact event can have small position error and a delayed/overshooting derivative.
    # Report settling separately from compute latency. Five consecutive valid samples required.
    settling=[]
    for event,g in enumerate(truth):
        if g['derivative_valid']!='0':continue
        settled=None
        for start in range(event+1,len(rows)-4):
            good=True
            for j in range(start,start+5):
                r,expected=rows[j],truth[j]
                speed=math.hypot(float(expected['vx']),float(expected['vy']))
                error=math.hypot(float(r['vx_px_s'])-float(expected['vx']),float(r['vy_px_s'])-float(expected['vy']))
                if r['prediction_valid']!='1' or error>max(2.,.1*speed):good=False;break
            if good:
                settled=dict(first_settled_frame=start,delay_frames=start-event,
                             delay_s=float(truth[start]['time_s'])-float(g['time_s']))
                break
        settling.append(dict(event_frame=event,settling=settled))
    return dict(frames=len(rows), position_threshold_px=threshold, visible_frames=visible, hidden_frames=hidden,
                visible_observation_rate=ratio(accepted_visible,visible),
                accurate_visible_observation_rate=ratio(accurate_visible,visible),
                accurate_valid_output_rate=ratio(valid_accurate,len(rows)),
                valid_output_frames=len(valid_errors), accepted_frames=len(accepted_errors),
                inaccurate_accepted_frames=false_updates, hidden_accepted_frames=hidden_updates,
                longest_without_accurate_observation_frames=longest_run,
                reacquisition=recoveries, valid_state_reacquisition=state_recoveries, by_arc=groups,
                accepted_position_error_px=describe(accepted_errors), all_output_position_error_px=describe(output_errors),
                valid_output_position_error_px=describe(valid_errors),
                velocity_vector_error_px_s=describe(velocity_errors),
                acceleration_vector_error_px_s2=describe(acceleration_errors),
                heading_error_deg=describe(heading_errors), next_position_error_px=describe(predictions),
                velocity_settling_after_events=settling,
                accepted_position_error_over_major_sigma=describe(sigma_ratios),
                empirical_within_2p45_major_sigma=ratio(sum(x<=2.45 for x in sigma_ratios),len(sigma_ratios)),
                derivative_warmup_frames=warmup)
