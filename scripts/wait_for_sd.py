"""Wait until A1111 API responds. Usage: wait_for_sd.py [base_url] [timeout_sec]"""
import sys
import time
import urllib.error
import urllib.request

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"
timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 300
url = base.rstrip("/") + "/sdapi/v1/samplers"
deadline = time.time() + timeout
start = time.time()

print("Waiting for A1111 at %s" % base)
print("(Watch the 'Automatic1111' window for download / model load progress)")
print()

while time.time() < deadline:
    elapsed = int(time.time() - start)
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if r.status == 200:
                print()
                print("A1111 ready after %ds" % elapsed)
                sys.exit(0)
    except (urllib.error.URLError, TimeoutError):
        pass
    print("  ... still waiting (%ds / %ds)" % (elapsed, timeout), flush=True)
    time.sleep(3)

print()
print("Timeout after %ds - A1111 API did not respond." % timeout)
print("Check the Automatic1111 window for errors, or start A1111 manually:")
print("  sd-webui\\start-a1111.bat")
sys.exit(1)
