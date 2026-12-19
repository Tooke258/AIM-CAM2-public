"""Persistent panel settings. No hardware imports or activity."""
import ipaddress
import json
from pathlib import Path
from roi_geometry import DEFAULT_ROI,ROI_FIELDS,ROI_LIMITS,from_settings,edit_roi

DEFAULTS=dict(output_enabled=True,light_enabled=True,bind='10.6.100.1',port=18766,seconds=120,
              screen_mode='dark',preview_hz=0,producer_nice=None,max_age_ms=100,ack_timeout_ms=250,
              exposure_us=None)
EXPOSURE_OPTIONS=(None,2500,2750,3000)
DEFAULTS.update(zip(ROI_FIELDS,DEFAULT_ROI))
INTEGER_LIMITS=dict(port=(1024,65535),seconds=(0,86400),max_age_ms=(10,1000),ack_timeout_ms=(50,5000))
INTEGER_LIMITS.update(ROI_LIMITS)
OUTPUT_EDIT_FIELDS=('bind','port','max_age_ms','ack_timeout_ms')


def validate(value):
    if not isinstance(value,dict):raise ValueError('Settings must be an object')
    result=dict(DEFAULTS);result.update({k:v for k,v in value.items() if k in DEFAULTS})
    if not isinstance(result['bind'],str):raise ValueError('Bind must be an IPv4 address string')
    ipaddress.IPv4Address(result['bind'])
    if type(result['output_enabled']) is not bool:raise ValueError('Output must be ON or OFF')
    if type(result['light_enabled']) is not bool:raise ValueError('Light must be ON or OFF')
    for key,(low,high) in INTEGER_LIMITS.items():
        if type(result[key]) is not int or not low<=result[key]<=high:raise ValueError(key+' must be an integer in '+str(low)+'..'+str(high))
    from_settings(result)
    if result['screen_mode'] not in ('dark','status','stats'):raise ValueError('Invalid screen mode')
    if result['exposure_us'] is not None and (type(result['exposure_us']) is not int or result['exposure_us'] not in EXPOSURE_OPTIONS):
        raise ValueError('Exposure must be BASELINE, 2500, 2750 or 3000 us')
    if type(result['preview_hz']) is not int or result['preview_hz'] not in (0,1,2,5):raise ValueError('Invalid preview sampling')
    if result['producer_nice'] is not None and (type(result['producer_nice']) is not int or result['producer_nice'] not in (0,-10)):
        raise ValueError('Invalid producer nice')
    return result


def load(path):
    try:return validate(json.loads(Path(path).read_text(encoding='utf-8'))),None
    except FileNotFoundError:return dict(DEFAULTS),None
    except (OSError,ValueError,TypeError) as error:return dict(DEFAULTS),'Settings reset: '+str(error)


def apply_edit(settings,key,text):
    """Commit one panel edit atomically, including the paired ROI adjustment."""
    if key not in OUTPUT_EDIT_FIELDS+ROI_FIELDS:raise ValueError('Unknown editable setting: '+str(key))
    value=text if key=='bind' else int(text)
    candidate=dict(settings)
    if key in ROI_FIELDS:candidate.update(zip(ROI_FIELDS,edit_roi(from_settings(settings),key,value)))
    else:candidate[key]=value
    return validate(candidate)


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(validate(value),indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)
