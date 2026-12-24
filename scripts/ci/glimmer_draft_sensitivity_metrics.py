"""Numpy-only distances, signed summaries and seeded orders for the draft diagnostic.

`distances` uses the fixed draft comparator's definitions: one relative RMSE, one
relative peak and one cosine distance per row. `signed` adds what a norm hides:
a consistent sign, a changed magnitude, a displaced row or one bad channel.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

DENOMINATOR_FLOOR=2.**-10  # Equal to the comparator's floor; a test binds the two.
METRICS=('relative_rmse','peak_relative_abs','cosine_distance')
ROW_LIMIT=16               # Per-row records are kept only for block planes.
STEP=2.**-8                # Largest relative rounding error of one BF16 value.


def order(seed,name,size):
    """One repeatable permutation for a named contraction."""
    if type(seed) is not int or not isinstance(name,str) or type(size) is not int or size<1:
        raise ValueError('wrong contraction order request')
    key=int.from_bytes(hashlib.sha256(f'{seed}/{name}/{size}'.encode()).digest()[:16],'little')
    # Raw generator words and a stable sort: independent of numpy's shuffle version.
    return np.argsort(np.random.PCG64(key).random_raw(size),kind='stable').astype(np.int64)


def matrix(value):
    array=np.asarray(value)
    if array.ndim!=2 or array.size==0 or not np.isfinite(array).all():
        raise ValueError('nonfinite or wrongly shaped draft plane')
    return array.astype(np.float64)


def pair(expected,actual):
    a,b=matrix(expected),matrix(actual)
    if a.shape!=b.shape:
        raise ValueError('draft planes have different shapes')
    return a,b


def distances(expected,actual):
    """Per-row [relative_rmse, peak_relative_abs, cosine_distance]."""
    a,b=pair(expected,actual);d=b-a
    aa,bb=np.einsum('ij,ij->i',a,a),np.einsum('ij,ij->i',b,b)
    rmse=np.sqrt(np.einsum('ij,ij->i',d,d)/a.shape[1])/np.maximum(DENOMINATOR_FLOOR,np.sqrt(aa/a.shape[1]))
    peak=np.abs(d).max(1)/np.maximum(DENOMINATOR_FLOOR,np.abs(a).max(1))
    with np.errstate(divide='ignore',invalid='ignore'):
        cosine=np.clip(1-np.einsum('ij,ij->i',a,b)/np.sqrt(aa*bb),0,2)
    cosine=np.where((aa==0)&(bb==0),0,np.where((aa==0)|(bb==0),1,cosine))
    cosine=np.where((d==0).all(1),0,cosine)
    return np.stack((rmse,peak,cosine),1)


def rms(value):
    return float(np.sqrt(np.mean(np.square(value))))


def steps(expected,actual):
    """RMS error as a multiple of half a unit in the last BF16 place at the plane's RMS."""
    a,b=pair(expected,actual)
    return rms(b-a)/max(DENOMINATOR_FLOOR*STEP,rms(a)*STEP)


def displaced_rows(a,b):
    """Rows nearer to another expected row, split into (displaced, ambiguous).

    Repeated mask tokens give expected rows that differ by rounding alone, so the
    nearest of them is arbitrary. A row is displaced only when the two expected rows
    are further apart than one BF16 rounding and than twice the remaining distance.
    """
    if len(a)==1:
        return [],[]
    gap=np.einsum('ij,ij->i',a,a)[None,:]+np.einsum('ij,ij->i',b,b)[:,None]-2*(b@a.T)
    displaced,ambiguous=[],[]
    for i,j in enumerate(gap.argmin(1).tolist()):
        own,near=np.linalg.norm(b[i]-a[i]),np.linalg.norm(b[i]-a[j])
        if i==j or not near<own:
            continue
        apart=np.linalg.norm(a[i]-a[j])
        (displaced if apart>2*max(near,STEP*np.linalg.norm(a[i])) else ambiguous).append([i,j])
    return displaced,ambiguous


def signed(expected,actual):
    a,b=pair(expected,actual);d=b-a;n=d.size
    positive,negative=int((d>0).sum()),int((d<0).sum());changed=positive+negative
    outward=int((d*np.sign(a)>0).sum());inward=int((d*np.sign(a)<0).sum())
    scale=max(DENOMINATOR_FLOOR,rms(a));spread=float(d.std())
    mean=float(d.mean());aa=float(np.sum(a*a))
    rows=distances(a,b);worst=int(rows[:,0].argmax())
    channel=np.sqrt(np.mean(d*d,axis=0));c=int(channel.argmax())
    moved,unclear=displaced_rows(a,b)
    # Equal values with different bytes: +0 against -0.
    zeros=int(((d==0)&(np.signbit(a)!=np.signbit(b))).sum())
    result=dict(rows=int(a.shape[0]),columns=int(a.shape[1]),changed=changed,sign_of_zero=zeros,
                mean_error=mean,mean_error_over_rms=mean/scale,
                mean_error_t=mean/(spread/math.sqrt(n)) if spread else 0. if not changed else math.copysign(math.sqrt(n),mean),
                sign_balance=0. if not changed else (positive-negative)/changed,
                magnitude_balance=0. if not outward+inward else (outward-inward)/(outward+inward),
                magnitude_ratio=rms(b)/rms(a) if aa else 0.,gain=float(np.sum(a*b))/aa if aa else 0.,
                rms_error_steps=steps(a,b),worst=dict(zip(METRICS,rows.max(0).tolist(),strict=True)),
                worst_row=dict(index=worst,relative_rmse=float(rows[worst,0]),mean_error_over_rms=float(d[worst].mean())/scale),
                worst_channel=dict(index=c,rms_error_over_rms=float(channel[c])/scale,mean_error_over_rms=float(d[:,c].mean())/scale),
                displaced_rows=len(moved),first_displaced_rows=moved[:ROW_LIMIT],ambiguous_rows=len(unclear))
    if len(a)<=ROW_LIMIT:
        result['row_relative_rmse']=rows[:,0].tolist()
    else:
        result['row_band_relative_rmse']=[float(part.max()) for part in np.array_split(rows[:,0],ROW_LIMIT)]
    return result


def nearest(actual,alternatives):
    """RMS distance to each named equation; the first is the frozen one."""
    values={name:rms(matrix(actual)-matrix(value)) for name,value in alternatives.items()}
    first=next(iter(values));best=min(values,key=values.get)
    return dict(rms_error=values,nearest=best if values[best]<values[first] else first)
