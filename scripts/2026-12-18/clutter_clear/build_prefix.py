from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text()
signature='extern "C" int execute('
prefix,body=src.split(signature)
mark='    for (int axis = 0; axis < 6; axis++) {'
assert body.count(mark)==1
Path(sys.argv[2]).write_text(signature.replace('execute','old_lift')+body.split(mark)[0]+'    (void)branch; (void)axes; (void)stress_steps;\n    return pass;\n}\n')
