# As run on 2026-12-20 from the repo root with noise_opt_prototype_body.py copied there as proto_body.py:
#   CASE_NAME=... HOI_GUIDANCE_TAG=proto_tag PROTO_TARGET=target.npy PROTO_OUT=outdir python noise_opt_prototype_run.py
s=open('reproduction/guidance/grab3_run.py').read()
a="exec(compile(open('reproduction/guidance/grab3_impl.py').read(),'reproduction/guidance/grab3_impl.py','exec'))"
assert a in s
exec(compile(s.replace(a,"exec(open('proto_body.py').read())"),'grab3_run_proto','exec'))
