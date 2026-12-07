// Snow-Q microcontroller sketch (STM32U585 on the UNO Q).
//
// Owns every actuator and the hard safety limits, independent of Linux:
//   sign   = 8x13 LED matrix: scrolling text (own 5x7 font) and icons
//   scarf  = 8 plain LEDs on D2-D8, D10; software PWM, brightness cap, random twinkle
//   arm    = servo on D9; angle clamp ARM_MIN..ARM_MAX and slew-rate limit
//   hat    = MPU-6050 (Qwiic/Wire1, or header SDA/SCL, or A4/A5) at 200 Hz:
//            gravity/tilt complementary filter, gyro-integrated yaw, tap detector,
//            tip-over cutoff
//   safety = watchdog (no poll from Linux for 3 s), e-stop button on D12, /stop,
//            tip-over: servo to rest, scarf off, sign "!"
//
// Linux calls these over the Arduino Bridge. Every function takes one int (or
// nothing) and returns an int or a String: the signatures our earlier UNO Q apps
// proved, so multi-field commands are packed into one int (see python/hw.py).
// Handlers only set variables; loop() does all I/O, so nothing races the bus.

#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>
#include <Servo.h>
#include <Wire.h>
#include <math.h>
#include <zephyr/kernel.h>   // irq_lock for a safe servo detach

const float D2R = 0.01745329f, R2D = 57.2957795f;

// ---------------------------------------------------------------- pins / limits
const int SCARF_N = 8;
const int SCARF_PINS[SCARF_N] = {2, 3, 4, 5, 6, 7, 8, 10};
const int SERVO_PIN = 9;
const int BUTTON_PIN = 12;            // e-stop: button between D12 and GND

const int ARM_MIN = 0, ARM_MAX = 120; // hard clamp, whatever Linux asks
const int ARM_REST = 10;
const int WAVE_HI = 110, WAVE_LO = 60;
const unsigned long ARM_HOLD_MS = 500;   // pulses stop this long after the arm arrives (anti-twitch)
const float SLEW_DPS = 150.0;         // max arm speed, deg/s
const int PWM_LEVELS = 16;            // scarf brightness 0..15
const int BRIGHT_CAP = 10;            // max level (~65% duty): current + heat cap
const int GLOW_LEVEL = 2;
const unsigned long WATCHDOG_MS = 3000;

// ---------------------------------------------------------------- state (set by Bridge handlers)
volatile int safe_code = 0;           // 0 ok, 1 tilt, 2 watchdog, 3 button, 4 /stop
volatile unsigned long last_poll = 0;
volatile bool seen_poll = false;
volatile uint32_t poll_seq = 0, wd_trips = 0, estops = 0, taps = 0;

Arduino_LED_Matrix matrix;
Servo servo;

// ================================================================ font (5x7, ASCII 32..126, bit0 = top row)
const uint8_t FONT[95][5] = {
  {0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},{0x14,0x7F,0x14,0x7F,0x14},
  {0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},{0x36,0x49,0x56,0x20,0x50},{0x00,0x08,0x07,0x03,0x00},
  {0x00,0x1C,0x22,0x41,0x00},{0x00,0x41,0x22,0x1C,0x00},{0x2A,0x1C,0x7F,0x1C,0x2A},{0x08,0x08,0x3E,0x08,0x08},
  {0x00,0x80,0x70,0x30,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x00,0x60,0x60,0x00},{0x20,0x10,0x08,0x04,0x02},
  {0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},{0x72,0x49,0x49,0x49,0x46},{0x21,0x41,0x49,0x4D,0x33},
  {0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x31},{0x41,0x21,0x11,0x09,0x07},
  {0x36,0x49,0x49,0x49,0x36},{0x46,0x49,0x49,0x29,0x1E},{0x00,0x00,0x14,0x00,0x00},{0x00,0x40,0x34,0x00,0x00},
  {0x00,0x08,0x14,0x22,0x41},{0x14,0x14,0x14,0x14,0x14},{0x00,0x41,0x22,0x14,0x08},{0x02,0x01,0x59,0x09,0x06},
  {0x3E,0x41,0x5D,0x59,0x4E},{0x7C,0x12,0x11,0x12,0x7C},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
  {0x7F,0x41,0x41,0x41,0x3E},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},{0x3E,0x41,0x41,0x51,0x73},
  {0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},
  {0x7F,0x40,0x40,0x40,0x40},{0x7F,0x02,0x1C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
  {0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},{0x26,0x49,0x49,0x49,0x32},
  {0x03,0x01,0x7F,0x01,0x03},{0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},
  {0x63,0x14,0x08,0x14,0x63},{0x03,0x04,0x78,0x04,0x03},{0x61,0x59,0x49,0x4D,0x43},{0x00,0x7F,0x41,0x41,0x41},
  {0x02,0x04,0x08,0x10,0x20},{0x00,0x41,0x41,0x41,0x7F},{0x04,0x02,0x01,0x02,0x04},{0x40,0x40,0x40,0x40,0x40},
  {0x00,0x03,0x07,0x08,0x00},{0x20,0x54,0x54,0x78,0x40},{0x7F,0x28,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x28},
  {0x38,0x44,0x44,0x28,0x7F},{0x38,0x54,0x54,0x54,0x18},{0x00,0x08,0x7E,0x09,0x02},{0x18,0xA4,0xA4,0x9C,0x78},
  {0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x40,0x3D,0x00},{0x7F,0x10,0x28,0x44,0x00},
  {0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x78,0x04,0x78},{0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},
  {0xFC,0x18,0x24,0x24,0x18},{0x18,0x24,0x24,0x18,0xFC},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x24},
  {0x04,0x04,0x3F,0x44,0x24},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},{0x3C,0x40,0x30,0x40,0x3C},
  {0x44,0x28,0x10,0x28,0x44},{0x4C,0x90,0x90,0x90,0x7C},{0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},
  {0x00,0x00,0x77,0x00,0x00},{0x00,0x41,0x36,0x08,0x00},{0x02,0x01,0x02,0x04,0x02}};

// ================================================================ icons (8 rows x 13 cols)
const char *ICONS[8][8] = {
  {"...#..#..#...", "....#.#.#....", ".....###.....", "...#######...",   // 0 snowflake
   ".....###.....", "....#.#.#....", "...#..#..#...", "............."},
  {"...##...##...", "..####.####..", "..#########..", "...#######...",   // 1 heart
   "....#####....", ".....###.....", "......#......", "............."},
  {"....#####....", "...#.....#...", "..#.#...#.#..", "..#.......#..",   // 2 smile
   "..#.#...#.#..", "..#..###..#..", "...#.....#...", "....#####...."},
  {"......#......", ".....###.....", "....#####....", ".....###.....",   // 3 tree
   "....#####....", "...#######...", "......#......", "......#......"},
  {".............", "...........#.", "..........#..", ".........#...",   // 4 check
   "..#.....#....", "...#...#.....", "....#.#......", ".....#......."},
  {".....###.....", "....#...#....", "........#....", ".......#.....",   // 5 question
   "......#......", ".............", "......#......", "............."},
  {"......#......", "......#......", "......#......", "......#......",   // 6 bang (safe state)
   "......#......", ".............", "......#......", "............."},
  {".............", ".............", ".............", ".............",   // 7 blank
   ".............", ".............", ".............", "............."}};

// ================================================================ sign
uint8_t frame[8 * 13];
char text_buf[44];
volatile int text_len = 0;
volatile int sign_mode = 0;           // 0 icon, 1 static text, 2 scrolling text
volatile int sign_icon_id = 0;
volatile int scroll_ms = 75;
volatile bool sign_dirty = true;
int scroll_x = 13;
unsigned long next_scroll = 0;
volatile bool sign_busy = false;      // first pass of a scroll not finished

int text_width() { return text_len > 0 ? text_len * 6 - 1 : 0; }

void draw_char(char ch, int x0) {
  if (ch < 32 || ch > 126) ch = '?';
  const uint8_t *g = FONT[ch - 32];
  for (int c = 0; c < 5; c++) {
    int x = x0 + c;
    if (x < 0 || x >= 13) continue;
    for (int r = 0; r < 8; r++)
      if (g[c] & (1 << r)) frame[r * 13 + x] = 7;
  }
}

void render_sign() {
  memset(frame, 0, sizeof(frame));
  if (sign_mode == 0) {
    for (int r = 0; r < 8; r++)
      for (int c = 0; c < 13; c++)
        if (ICONS[sign_icon_id][r][c] == '#') frame[r * 13 + c] = (sign_icon_id == 0) ? 3 : 7;
  } else {
    int x0 = (sign_mode == 1) ? (13 - text_width()) / 2 : scroll_x;
    for (int i = 0; i < text_len; i++) draw_char(text_buf[i], x0 + i * 6);
  }
  matrix.draw(frame);
}

void update_sign(unsigned long now) {
  if (sign_mode == 2 && (long)(now - next_scroll) >= 0) {
    next_scroll = now + scroll_ms;
    scroll_x--;
    if (scroll_x < -text_width()) { scroll_x = 13; sign_busy = false; }
    sign_dirty = true;
  }
  if (sign_dirty) { sign_dirty = false; render_sign(); }
}

void show_icon(int id) {
  sign_icon_id = constrain(id, 0, 7);
  sign_mode = 0;
  sign_busy = false;
  sign_dirty = true;
}

int sign_clear(int) { text_len = 0; return 1; }

int sign_push(int packed) {           // 4 chars, 7 bits each (python/hw.py pack_text)
  for (int j = 0; j < 4; j++) {
    char c = (packed >> (7 * j)) & 0x7F;
    if (c == 0) break;
    if (text_len < 40) text_buf[text_len++] = c;
  }
  return text_len;
}

int sign_show(int ms_per_col) {       // returns ms for one full pass
  if (safe_code == 1) return 0;
  scroll_ms = constrain(ms_per_col, 30, 300);
  if (text_width() <= 13) {
    sign_mode = 1;
    sign_busy = false;
    sign_dirty = true;
    return 1500;
  }
  scroll_x = 13;
  next_scroll = millis();
  sign_busy = true;
  sign_mode = 2;
  sign_dirty = true;
  return (text_width() + 13) * scroll_ms;
}

int sign_icon(int id) {
  if (safe_code == 1) return 0;
  show_icon(id);
  return 1;
}

// ================================================================ scarf (software PWM)
volatile uint8_t level_target[SCARF_N];
float level_now[SCARF_N];
bool pin_on[SCARF_N];
int sc_mode = 0, sc_mask = 0, sc_speed = 1;
unsigned long sc_until = 0;           // overlay end (0 = none)
int prev_mode = 0, prev_mask = 0, prev_speed = 1;
unsigned long twinkle_next[SCARF_N];
volatile int pending_scarf = -1;      // set by Bridge, applied in loop

void apply_scarf(int mode, int mask, int speed) {
  sc_mode = mode; sc_mask = mask; sc_speed = speed;
  for (int i = 0; i < SCARF_N; i++) twinkle_next[i] = millis() + random(0, 300);
}

void scarf_off_now() {
  sc_mode = 0; sc_until = 0;
  for (int i = 0; i < SCARF_N; i++) { level_target[i] = 0; level_now[i] = 0; }
}

int scarf(int code) {                 // mode | speed<<4 | mask<<8 | duration_s<<16
  if (safe_code != 0) return -1;
  pending_scarf = code;
  return 1;
}

void update_scarf(unsigned long now, float dt) {
  if (pending_scarf >= 0) {
    int code = pending_scarf;
    pending_scarf = -1;
    int mode = code & 0x0F, speed = (code >> 4) & 0x03, mask = (code >> 8) & 0xFF, dur = (code >> 16) & 0xFF;
    if (dur > 0 && mode != 0) {        // temporary overlay, then back to what was there
      if (sc_until == 0) { prev_mode = sc_mode; prev_mask = sc_mask; prev_speed = sc_speed; }
      sc_until = now + dur * 1000UL;
    } else {
      sc_until = 0;
    }
    apply_scarf(mode, mask, speed);
  }
  if (sc_until && (long)(now - sc_until) >= 0) {
    sc_until = 0;
    apply_scarf(prev_mode == 3 ? 2 : prev_mode, prev_mask, prev_speed);   // never restore a twinkle forever
  }
  const float fade_rate[3] = {4.0, 8.0, 16.0};      // levels per second
  const int twinkle_ms[3][2] = {{250, 900}, {120, 500}, {50, 250}};
  for (int i = 0; i < SCARF_N; i++) {
    bool on = sc_mask & (1 << i);
    int tgt = 0;
    switch (sc_mode) {
      case 1: tgt = on ? BRIGHT_CAP : 0; level_now[i] = tgt; break;     // solid
      case 2: tgt = on ? GLOW_LEVEL : 0; level_now[i] = tgt; break;     // glow
      case 3:                                                           // twinkle: own random timer per LED
        if (on && (long)(now - twinkle_next[i]) >= 0) {
          level_now[i] = level_now[i] > 0 ? 0 : BRIGHT_CAP;
          twinkle_next[i] = now + random(twinkle_ms[sc_speed][0], twinkle_ms[sc_speed][1]);
        }
        if (!on) level_now[i] = 0;
        tgt = level_now[i];
        break;
      case 4: tgt = on ? BRIGHT_CAP : 0; break;                         // fade in
      case 5: tgt = on ? GLOW_LEVEL : 0; break;                         // fade out to glow
      default: tgt = 0; level_now[i] = 0;
    }
    if (sc_mode == 4 || sc_mode == 5) {
      float step = fade_rate[sc_speed] * dt;
      if (level_now[i] < tgt) level_now[i] = min((float)tgt, level_now[i] + step);
      else level_now[i] = max((float)tgt, level_now[i] - step);
    }
    level_target[i] = (uint8_t)min((int)(level_now[i] + 0.5f), BRIGHT_CAP);
  }
}

volatile unsigned long diag_until = 0;   // wiring check: all scarf pins fully HIGH, no PWM

// Software PWM from a Zephyr timer interrupt, not from loop(): loop() gets held up by IMU
// I2C reads, Bridge RPCs and the servo library's 4 us interrupt, and every hold-up stretched
// an on/off phase = visible flicker. The timer fires every 200 us (2 ticks of the 10 kHz
// kernel clock) regardless of loop(), so the duty cycle stays steady.
// 16 slots x 200 us = 3.2 ms period (~312 Hz, well above visible flicker).
const int PWM_SLOT_US = 200;
struct k_timer scarf_timer;
volatile uint8_t pwm_slot = 0;

void scarf_pwm_isr(struct k_timer *) {
  uint8_t slot = pwm_slot;
  pwm_slot = (slot + 1) % PWM_LEVELS;
  bool diag = diag_until && (long)(millis() - diag_until) < 0;
  for (int i = 0; i < SCARF_N; i++) {
    bool on = diag || level_target[i] > slot;
    if (on != pin_on[i]) { digitalWrite(SCARF_PINS[i], on ? HIGH : LOW); pin_on[i] = on; }
  }
}

void scarf_pwm_start() {
  k_timer_init(&scarf_timer, scarf_pwm_isr, NULL);
  k_timer_start(&scarf_timer, K_USEC(PWM_SLOT_US), K_USEC(PWM_SLOT_US));
}

// ================================================================ arm (servo)
float arm_now = ARM_REST;
int arm_target = ARM_REST;
int wave_left = 0;                    // half-waves still to do
volatile int pending_arm = -1, pending_wave = 0;

int arm_set(int deg) {
  if (safe_code != 0) return -1;
  int d = constrain(deg, ARM_MIN, ARM_MAX);
  pending_wave = 0;
  pending_arm = d;
  return d;
}

int arm_wave(int times) {             // returns ms the wave will take
  if (safe_code != 0) return 0;
  int t = constrain(times, 1, 5);
  pending_wave = t;
  float path = (WAVE_HI - ARM_REST) + t * 2.0 * (WAVE_HI - WAVE_LO) + (WAVE_HI - ARM_REST);
  return (int)(path / SLEW_DPS * 1000) + 300;
}

int arm_pos(int) { return (int)(arm_now + 0.5); }

void update_arm(float dt) {
  if (pending_wave > 0) { wave_left = pending_wave * 2; pending_wave = 0; arm_target = WAVE_HI; }
  if (pending_arm >= 0) { wave_left = 0; arm_target = pending_arm; pending_arm = -1; }
  arm_target = constrain(arm_target, ARM_MIN, ARM_MAX);
  float step = SLEW_DPS * dt;
  if (fabs(arm_target - arm_now) <= step) {
    arm_now = arm_target;
    if (wave_left > 0) {
      wave_left--;
      arm_target = wave_left == 0 ? ARM_REST : (wave_left % 2 ? WAVE_LO : WAVE_HI);
    }
  } else {
    arm_now += (arm_target > arm_now) ? step : -step;
  }
  // Anti-twitch: pulses only while the arm moves, then off ARM_HOLD_MS after it arrives.
  // The Zephyr Servo lib bit-bangs each pulse from a 4 us timer interrupt, so other
  // interrupts (IMU I2C, Bridge serial) make the pulse width wobble = twitching at rest.
  // With no pulses the servo just holds still (a light arm doesn't sag).
  static int written = -1;
  static bool attached = true;            // setup() attaches
  static unsigned long still_since = 0;
  bool moving = fabs(arm_target - arm_now) > 0.01 || wave_left > 0;
  bool diag = diag_until && (long)(millis() - diag_until) < 0;   // /test hold keeps pulses on
  if (moving || diag) {
    if (!attached) { servo.attach(SERVO_PIN); attached = true; written = -1; }
    still_since = millis();
  }
  if (attached) {
    int w = (int)(arm_now + 0.5);
    if (w != written) { servo.write(w); written = w; }
    if (!moving && !diag && millis() - still_since > ARM_HOLD_MS) {
      unsigned int key = irq_lock();      // the timer ISR walks the servo list: don't free under it
      servo.detach();
      irq_unlock(key);
      digitalWrite(SERVO_PIN, LOW);       // detach can leave the pin HIGH mid-pulse
      attached = false;
    }
  }
}

// ================================================================ IMU (MPU-6050)
TwoWire *bus = &Wire1;
uint8_t mpu_addr = 0x68;
bool have_mpu = false;
String imu_where = "MPU-6050 not found";
float bias[3] = {0, 0, 0};
float up[3] = {0, 0, 1};              // gravity direction (sensor frame) at calibration
float g_est[3] = {0, 0, 1};
float yaw = 0, tilt = 0, pitch = 0, roll = 0, amag = 1, peak = 0;
bool calibrated = false;
volatile bool cal_request = true;
int cal_n = 0;
float cal_g[3], cal_a[3], cal_a2 = 0;
volatile int tap_mg = 600, tap_max_ms = 80, tilt_limit = 45;
bool in_spike = false;
unsigned long spike_t = 0, last_tap = 0, tilt_since = 0, upright_since = 0;
unsigned long last_imu_us = 0;

void mpu_write(uint8_t reg, uint8_t val) {
  bus->beginTransmission(mpu_addr); bus->write(reg); bus->write(val); bus->endTransmission();
}

bool find_mpu() {                     // same search as campus-nav: Qwiic, header, A4/A5
  TwoWire *buses[3] = {&Wire1, &Wire, &Wire2};
  const char *names[3] = {"Qwiic", "header SDA/SCL", "A4/A5"};
  const uint8_t addrs[2] = {0x68, 0x69};
  for (int b = 0; b < 3; b++) {
    buses[b]->begin();
    buses[b]->setClock(400000);
    for (int a = 0; a < 2; a++) {
      buses[b]->beginTransmission(addrs[a]);
      if (buses[b]->endTransmission() == 0) {
        bus = buses[b]; mpu_addr = addrs[a];
        imu_where = String("MPU-6050 on ") + names[b] + " at 0x" + String(addrs[a], HEX);
        return true;
      }
    }
  }
  imu_where = "MPU-6050 not found on Qwiic, header SDA/SCL or A4/A5";
  return false;
}

void mpu_setup() {
  mpu_write(0x6B, 0x00); delay(100);
  mpu_write(0x6B, 0x01);              // gyro PLL clock
  mpu_write(0x1A, 0x01);              // DLPF ~184 Hz: keeps short tap spikes
  mpu_write(0x19, 0x04);              // 1 kHz / 5 = 200 Hz
  mpu_write(0x1B, 0x10);              // +/-1000 deg/s (32.8 counts per deg/s)
  mpu_write(0x1C, 0x10);              // +/-8 g (4096 counts per g)
}

bool mpu_read(int16_t v[6]) {
  bus->beginTransmission(mpu_addr);
  bus->write(0x3B);
  if (bus->endTransmission(false) != 0) return false;
  if (bus->requestFrom((int)mpu_addr, 14) != 14) return false;
  int16_t r[7];
  for (int i = 0; i < 7; i++) { uint8_t hi = bus->read(), lo = bus->read(); r[i] = (int16_t)((hi << 8) | lo); }
  v[0] = r[0]; v[1] = r[1]; v[2] = r[2]; v[3] = r[4]; v[4] = r[5]; v[5] = r[6];
  return true;
}

void normalize(float v[3]) {
  float n = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (n > 1e-6f) { v[0] /= n; v[1] /= n; v[2] /= n; }
}

void enter_safe(int code);

void imu_step(unsigned long now) {
  unsigned long us = micros();
  if (us - last_imu_us < 5000) return;          // 200 Hz
  float dt = last_imu_us ? (us - last_imu_us) / 1e6f : 0.005f;
  last_imu_us = us;
  if (dt > 0.1f) dt = 0.1f;
  int16_t v[6];
  if (!mpu_read(v)) { have_mpu = false; imu_where = "MPU-6050 stopped answering: check the cable"; return; }
  float a[3] = {v[0] / 4096.0f, v[1] / 4096.0f, v[2] / 4096.0f};
  float g[3] = {v[3] / 32.8f, v[4] / 32.8f, v[5] / 32.8f};
  if (a[0] == 0 && a[1] == 0 && a[2] == 0) { mpu_setup(); return; }   // woke up asleep after a power blip
  amag = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);

  if (cal_request) { cal_request = false; calibrated = false; cal_n = 0; cal_a2 = 0;
    for (int i = 0; i < 3; i++) { cal_g[i] = 0; cal_a[i] = 0; } }
  if (!calibrated) {                  // 2 s still: gyro bias + which way is up
    for (int i = 0; i < 3; i++) { cal_g[i] += g[i]; cal_a[i] += a[i]; }
    cal_a2 += amag * amag;
    if (++cal_n >= 400) {
      float m = 0;
      for (int i = 0; i < 3; i++) { bias[i] = cal_g[i] / cal_n; up[i] = cal_a[i] / cal_n; m += up[i] * up[i]; }
      float var = cal_a2 / cal_n - m;
      if (var > 0.002f) { cal_request = true; return; }   // moved during calibration: again
      normalize(up);
      for (int i = 0; i < 3; i++) g_est[i] = up[i];
      yaw = 0;
      calibrated = true;
    }
    return;
  }

  // gravity estimate: rotate with the gyro, pull gently toward the accelerometer (complementary)
  float w[3] = {(g[0] - bias[0]) * D2R, (g[1] - bias[1]) * D2R, (g[2] - bias[2]) * D2R};
  float c[3] = {w[1] * g_est[2] - w[2] * g_est[1], w[2] * g_est[0] - w[0] * g_est[2], w[0] * g_est[1] - w[1] * g_est[0]};
  for (int i = 0; i < 3; i++) g_est[i] -= dt * c[i];
  normalize(g_est);
  if (amag > 0.85f && amag < 1.15f) {
    float an[3] = {a[0] / amag, a[1] / amag, a[2] / amag};
    for (int i = 0; i < 3; i++) g_est[i] = 0.98f * g_est[i] + 0.02f * an[i];
    normalize(g_est);
  }
  float d = g_est[0] * up[0] + g_est[1] * up[1] + g_est[2] * up[2];
  tilt = acosf(constrain(d, -1.0f, 1.0f)) * R2D;
  pitch = atan2f(-g_est[0], sqrtf(g_est[1] * g_est[1] + g_est[2] * g_est[2])) * R2D;
  roll = atan2f(g_est[1], g_est[2]) * R2D;
  // yaw: rotation about the current vertical, integrated (drifts: no magnetometer)
  yaw += (w[0] * g_est[0] + w[1] * g_est[1] + w[2] * g_est[2]) * dt * R2D;
  if (yaw > 180) yaw -= 360;
  if (yaw < -180) yaw += 360;

  // tap: a short spike in |a| (hat tapped); long spikes are handling, not taps
  float dev = fabs(amag - 1.0f) * 1000.0f;
  if (dev / 1000.0f > peak) peak = dev / 1000.0f;
  if (!in_spike && dev > tap_mg) { in_spike = true; spike_t = now; }
  else if (in_spike && dev < tap_mg / 2) {
    in_spike = false;
    if (now - spike_t <= (unsigned long)tap_max_ms && now - last_tap > 400 && safe_code == 0) {
      taps++;
      last_tap = now;
    }
  }

  // tip-over: tilt beyond the limit for 0.5 s -> safe; upright (limit - 15) for 2 s -> clear
  if (tilt > tilt_limit) {
    upright_since = 0;
    if (!tilt_since) tilt_since = now;
    if (safe_code != 1 && now - tilt_since > 500) enter_safe(1);
  } else {
    tilt_since = 0;
    if (safe_code == 1 && tilt < tilt_limit - 15) {
      if (!upright_since) upright_since = now;
      if (now - upright_since > 2000) { safe_code = 0; show_icon(0); upright_since = 0; }
    }
  }
}

// ================================================================ safety
void enter_safe(int code) {
  safe_code = code;
  pending_scarf = -1; pending_wave = 0; pending_arm = -1;
  wave_left = 0;
  arm_target = ARM_REST;              // slewed, not snapped
  scarf_off_now();
  show_icon(6);                       // "!"
}

int safe_cmd(int on) {
  if (on) { enter_safe(4); return 4; }
  if (safe_code != 1) { safe_code = 0; show_icon(0); }   // tilt only clears by standing up
  return safe_code;
}

// ================================================================ Bridge: status
String poll() {
  last_poll = millis();
  seen_poll = true;
  poll_seq++;
  String s = String(poll_seq) + "," + String(taps) + "," + String(estops) + "," + String(safe_code) + ","
           + String(have_mpu ? 1 : 0) + "," + String(calibrated ? 0 : 1) + "," + String(tilt, 1) + ","
           + String(yaw, 1) + "," + String(pitch, 1) + "," + String(roll, 1) + "," + String(amag, 2) + ","
           + String(peak, 2) + "," + String((int)(arm_now + 0.5)) + "," + String(sign_busy ? 1 : 0) + ","
           + String(wd_trips);
  peak = 0;
  return s;
}

String imu_info() {
  return imu_where + (calibrated ? String(", gyro bias deg/s ") + String(bias[0], 2) + " " + String(bias[1], 2)
                                    + " " + String(bias[2], 2) : String(", calibrating (hold still)"));
}

int imu_cal(int) { cal_request = true; return 1; }
int cfg_tap(int mg) { tap_mg = constrain(mg, 150, 4000); return tap_mg; }
int cfg_tapms(int ms) { tap_max_ms = constrain(ms, 10, 500); return tap_max_ms; }
int cfg_tilt(int deg) { tilt_limit = constrain(deg, 20, 80); return tilt_limit; }
int ping(int x) { return x; }

int diag_on(int ms) { diag_until = millis() + constrain(ms, 0, 30000); return 1; }

// Wiring check: how much of the time is each output pin actually HIGH? (40 ms of samples)
// LEDs on solid should read ~65% (the brightness cap); the servo pin ~5-12% (1-2.4 ms of every 20 ms).
String pins() {
  const int P[3] = {2, 3, SERVO_PIN};
  String s;
  for (int k = 0; k < 3; k++) {
    int hi = 0, n = 0;
    unsigned long t0 = micros();
    while (micros() - t0 < 40000UL) { hi += digitalRead(P[k]) == HIGH; n++; delayMicroseconds(20); }
    s += "D" + String(P[k]) + " high " + String(100.0 * hi / max(n, 1), 0) + "% ";
  }
  return s;
}

// ================================================================ setup / loop
void setup() {
  for (int i = 0; i < SCARF_N; i++) { pinMode(SCARF_PINS[i], OUTPUT); digitalWrite(SCARF_PINS[i], LOW); }
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  servo.attach(SERVO_PIN);
  servo.write(ARM_REST);
  matrix.begin();
  matrix.setGrayscaleBits(3);         // brightness 0..7
  randomSeed(analogRead(A0));

  Bridge.begin();
  Bridge.provide("ping", ping);
  Bridge.provide("pins", pins);
  Bridge.provide("diag_on", diag_on);
  Bridge.provide("poll", poll);
  Bridge.provide("imu_info", imu_info);
  Bridge.provide("imu_cal", imu_cal);
  Bridge.provide("cfg_tap", cfg_tap);
  Bridge.provide("cfg_tapms", cfg_tapms);
  Bridge.provide("cfg_tilt", cfg_tilt);
  Bridge.provide("sign_clear", sign_clear);
  Bridge.provide("sign_push", sign_push);
  Bridge.provide("sign_show", sign_show);
  Bridge.provide("sign_icon", sign_icon);
  Bridge.provide("scarf", scarf);
  Bridge.provide("arm_set", arm_set);
  Bridge.provide("arm_wave", arm_wave);
  Bridge.provide("arm_pos", arm_pos);
  Bridge.provide("safe", safe_cmd);

  // boot animation: scarf chase + snowflake
  for (int i = 0; i < SCARF_N; i++) { digitalWrite(SCARF_PINS[i], HIGH); delay(60); digitalWrite(SCARF_PINS[i], LOW); }
  show_icon(0);
  have_mpu = find_mpu();
  if (have_mpu) mpu_setup();
  scarf_pwm_start();                  // LED dimming runs from a timer from here on
}

void loop() {
  unsigned long now = millis();
  static unsigned long last_ctl = 0;
  static unsigned long last_find = 0;

  // e-stop button (debounced)
  static bool btn_prev = false;
  static unsigned long btn_t = 0;
  bool btn = digitalRead(BUTTON_PIN) == LOW;
  if (btn != btn_prev && now - btn_t > 30) {
    btn_t = now; btn_prev = btn;
    if (btn) { estops++; enter_safe(3); }
  }

  // watchdog: Linux polls 10x/s; 3 s of silence -> safe; polls again -> clear
  // signed compare: a poll can land between reading millis() and here (last_poll > now)
  long since_poll = (long)(millis() - last_poll);
  if (seen_poll && since_poll > (long)WATCHDOG_MS && safe_code == 0) { wd_trips++; enter_safe(2); }
  if (safe_code == 2 && since_poll < 500) { safe_code = 0; show_icon(0); }

  if (have_mpu) imu_step(now);
  else if (now - last_find > 3000) {
    last_find = now;
    have_mpu = find_mpu();
    if (have_mpu) { mpu_setup(); cal_request = true; }
  }

  if (now - last_ctl >= 20) {          // 50 Hz: arm, scarf animation, sign
    float dt = (now - last_ctl) / 1000.0f;
    if (dt > 0.2f) dt = 0.2f;
    last_ctl = now;
    update_arm(dt);
    update_scarf(now, dt);
    update_sign(now);
  }
}
