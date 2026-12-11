"""Only explicit legacy policies filter IK diagnostics."""

FINITE_CONTROLS = 'finite-three-controls/v2'
LEGACY='all-three-stages-3mm/v1'
SQUEEZE_DIAGNOSTIC='pregrasp-grasp-3mm-squeeze-diagnostic/v1'


def admit(stages,controls,lower,upper,policy=FINITE_CONTROLS):
    import numpy as np
    if policy not in (LEGACY,SQUEEZE_DIAGNOSTIC,FINITE_CONTROLS):raise ValueError('unknown stage admission policy')
    if len(stages)!=3:raise ValueError('three stage diagnostics required')
    reasons=[];q=np.asarray(controls)
    finite=q.shape==(3,29) and np.isfinite(q).all()
    if not finite:reasons.append('native_nonfinite')
    if not all(s.get('optimizer_success') is True for s in stages):reasons.append('optimizer_unsuccessful_or_missing')
    if not all(s.get('joint_limits_valid') is True for s in stages):reasons.append('saved_joint_limits_invalid_or_missing')
    if finite and not ((q[:,7:]>=lower).all() and (q[:,7:]<=upper).all()):reasons.append('native_joint_limits_invalid')
    if policy == FINITE_CONTROLS:
        return dict(executable=bool(finite), admission_policy=policy,
                    admission_reasons=[] if finite else ['native_nonfinite'],
                    diagnostic_flags=[reason for reason in reasons if reason != 'native_nonfinite'])
    errors=np.array([[s.get(k,np.nan) for k in ('reconstruction_error_m','palm_registration_error_m')] for s in stages],dtype=float)
    if not np.isfinite(errors).all():reasons.append('diagnostic_nonfinite_or_missing')
    count=2 if policy==SQUEEZE_DIAGNOSTIC else 3
    for i,name in enumerate(('pregrasp','grasp','squeeze')[:count]):
        if np.any(errors[i]>.003):reasons.append(name+'_over_3mm')
    return dict(executable=not reasons,admission_policy=policy,admission_reasons=reasons)
