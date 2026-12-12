"""Convert a save_state checkpoint to sampler weights and exit (holds a free-tier training slot only for seconds).
usage: to_sampler.py tinker://.../weights/stepNNNN NAME   -> prints the sampler_weights path"""
import os, sys, tinker
tc = tinker.ServiceClient().create_training_client_from_state(sys.argv[1]).result()
print(tc.save_weights_for_sampler(name=sys.argv[2]).result().path, flush=True)
os._exit(0)
