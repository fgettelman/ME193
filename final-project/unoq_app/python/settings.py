"""Every tunable number in one place. NOTES.md says why each value was chosen."""

NAME = "fiona"

# --- MQTT -------------------------------------------------------------------
BROKER = "test.mosquitto.org"
PORT = 8080                       # MQTT over WebSockets
WS_PATH = "/"                     # test.mosquitto.org serves websockets at the root ("/mqtt" also works)
CMD_TOPIC = f"ME193/q/{NAME}/cmd"
REPLY_TOPIC = NAME                # instructor's example replies on the bare topic "fiona"
STATUS_TOPIC = f"ME193/q/{NAME}/status"   # heartbeat JSON every HEARTBEAT_S (never subscribed)
DEBUG_TOPIC = f"ME193/q/{NAME}/debug"     # timing breakdowns and sensor logs for MEASUREMENTS.md
HEARTBEAT_S = 5

# Public broker: anyone can publish to our topic.
MAX_MSG_CHARS = 300
CMD_MIN_GAP_S = 2.0               # rate limit for normal commands (1 per 2 s)
QUEUE_MAX = 2                     # commands waiting behind the one running

# --- LLM (llama-server running natively on the board, see setup/) -------------
# The app runs in a container; the server runs on the board itself. llm.py tries
# these in order and remembers the first that answers.
LLM_URLS = ["http://127.0.0.1:8085", "http://host.docker.internal:8085", "http://172.17.0.1:8085",
            "http://GATEWAY:8085"]   # GATEWAY = the container's default route, filled in at runtime
LLM_MAX_TOKENS = 160
LLM_WARM_WAIT_S = 150               # a command sent during start-up waits this long for the warm-up
LLM_TIMEOUT_S = 30                # per command, prompt cache warm (measured 2.5-6 s); cold start is >60 s
USE_GRAMMAR = True                # Stage 3; False reproduces Stage 2 (free-form JSON)
FAST_PATH = True                  # regex shortcut for "write X on the matrix [then reply]"

# --- Plans ------------------------------------------------------------------
MAX_STEPS = 8
STEP_TIMEOUT_S = 30
PLAN_TIMEOUT_S = 90

# --- Scarf: 8 plain LEDs, one per pin (order = sketch's SCARF_PINS) ------------
SCARF_COLORS = ["blue", "white", "green", "green", "white", "none", "none", "none"]   # D2 D3 D4 D5 D6 D7 D8 D10
WARM_COLORS = ["all"]             # what a visitor sees (no red LEDs, so all of them)

# --- Arm (servo on D9; the sketch clamps independently) -----------------------
ARM_MIN, ARM_MAX = 0, 120

# --- Behaviors --------------------------------------------------------------
POLL_HZ = 10                      # MCU poll = heartbeat for the sketch's watchdog
NEAR_AREA = 0.12                  # person bbox / frame area that counts as "close" (calibrate!)
NEAR_FRAMES = 3                   # consecutive frames before reacting
LEAVE_S = 5                       # no person for this long = left (5 s: quick re-greet for demos; was 20)
GREET_WAVES = 2                   # arm waves when a person comes close
GREET_LATE_S = 15                 # arrival while busy: still greet if they're near when we're free
PERSON_CONF = 0.5
SIGN_HOLD_S = 20                  # text stays this long, then back to the snowflake
TWINKLE_S = 4                     # tap reaction length (at least; stretched to the message)
TAP_TEXT = "HAPPY HOLIDAYS!"       # scrolls on the sign when the hat is tapped

# --- IMU (MPU-6050 in the hat; filter runs on the MCU) ------------------------
TAP_MG = 600                      # |a| - 1 g spike, milli-g (calibrate with tools/imu_log.py)
TAP_MAX_MS = 80                   # spike must end within this (rejects handling)
TILT_DEG = 45                     # knocked-over cutoff

# --- Camera / person detector -----------------------------------------------
CAM_W, CAM_H = 320, 240
CAM_FPS = 3                       # detector rate; low on purpose (leaves CPU for the LLM)
CV_THREADS = 2
MODEL_DIR = "models"              # deploy.py --models puts MobileNet-SSD here
