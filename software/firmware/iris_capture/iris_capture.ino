#include <Servo.h>
Servo CRservo; 
Servo L1servo;
Servo L2servo;

//This sketch captures an array of positions, with horizontal steps (CR servo positions) and vertical steps (L1 and L2 servo positions)
//CR servo is the continuous rotation servo, which does not have feedback, therefore horizontal postion is only controlled by the duration after hitting a limit switch
//L1 and L2 Servos are D89MW which can control absolute position, so no timing is involved. You just write the position. 
//Sketch flow is as follow:
//set L1 and L2 servos to 90 degrees (center) and pauses waiting for D9.  This allow you time to attach servo arm at 45 degrees.  
//When D9 is pressed, the CR servo goes CW until it hits limit switch, then starts moving CCW
//The duration of the CCW movement (CRDelay1) sets the horizontal position of the array.
//Then CR servo stops, and the L1 servo passes through a series of positions, then L2 passes through a series of positions
//When the L1 and L2 servos are done, the CR servo is incremented by moving for a fixed time (CRDelay2)
//Then the L1 and L2 positions are repeated.
// When everythign is done, the LEDs are turned off, the L1/L2 Servos are parked at 90 degrees, and we go back to waiting for D9


int CRindex;  //index of CR steps
const int CRindexmax = 2;    //how many CR steps
const int CRDelay1 = 2400;   //initial delay in CR servo before starting the array capture;  This sets the start of the array.
const int CRDelay2 = 200;  // move servo this much between steps in the array. This sets the horizontal spacing of the array
int CRval;

int L1index;
int L2index;
int L1val;
int L2val;
const int initialL1val = 90;  //starting point, so we can attach the arm at a known position.
const int initialL2val = 90;
const int L1min = 100;       //Initial angle of the arm during a sweep, this sets the bottom of the array.
const int L2min = 126;
const int LDelay = 1500;     //delay between steps of arm; this is just for observation, and does not affect the array itself
const int L1indexmax = 3;   //this many servo steps (number of vertical steps).
const int L2indexmax =4;
const int L1step = 10;       //degrees between vertical steps.
const int L2step = 4;

//=============== camera capture (ir_capture.py on the PC) ===============
// Each L2 position: move servo, wait to settle, take one picture, move on.
const bool USE_CAMERA = true;            // false = run without the PC (uses LDelay pauses instead)
const bool TAKE_DARK_FRAME = true;       // one picture with all LEDs off at the start of each run
const int SETTLE_FIRST_MS = 600;         // first L2 position: ~34 deg move from the parked position
const int SETTLE_MS = 300;               // later positions: 2 deg steps
const unsigned long CAPTURE_TIMEOUT_MS = 30000;  // longer than exposure + save time
char tag[24];                            // image label, becomes part of the file name

volatile int CRmotion;  //current motion of the CR servo, takes one of the 3 values below.
const int CCW = 0;
const int still = 1;
const int CW = 3;

//   Pin2 = CCW limit switch INT0;  assumes NO switch and internal pullup
//   Pin3 = CW limit swtich INT1;   assumes NO switch and internal pullup
//   Pin4 = Continuous Rotation Servo
//   Pin5 = uppper LED servo
//   Pin6 = lower LED servo
//   Pin7 = upper LED on (Relay is set to active low so it matches non-relay mode)
//   Pin8 = lower LED on (Relay is set to active low so it matches non-relay mode)
//   Pin9 = switch to start a new cycle (or use reset button). Assumes a NO switch and internal pullup.


// Ask ir_capture.py on the PC to take one picture. Returns true once it is saved.
bool captureImage(const char *label) {
  Serial.print("CAP ");
  Serial.println(label);
  unsigned long t0 = millis();
  while (millis() - t0 < CAPTURE_TIMEOUT_MS) {
    if (Serial.available()) {
      String reply = Serial.readStringUntil('\n');
      reply.trim();
      if (reply.startsWith("OK")) return true;
      if (reply.startsWith("ERR")) return false;
    }
  }
  return false;  // timed out
}

// Tell ir_capture.py a new run is starting: it creates the next numbered run folder.
void startRun() {
  if (!USE_CAMERA) return;
  Serial.println("RUN");
  unsigned long t0 = millis();
  while (millis() - t0 < 5000) {
    if (Serial.available()) {
      String reply = Serial.readStringUntil('\n');
      reply.trim();
      if (reply.startsWith("OK") || reply.startsWith("ERR")) return;
    }
  }
}

// Capture with one retry; reports failures on the PC console.
void snap(const char *label) {
  if (!USE_CAMERA) return;
  if (captureImage(label)) return;
  Serial.print("capture failed, retrying: ");
  Serial.println(label);
  if (!captureImage(label)) {
    Serial.print("CAPTURE FAILED: ");
    Serial.println(label);
  }
}

// Wait until ir_capture.py answers, so no pictures are missed.
void waitForPC() {
  while (true) {
    Serial.println("HELLO");
    unsigned long t0 = millis();
    while (millis() - t0 < 500) {
      if (Serial.available()) {
        String s = Serial.readStringUntil('\n');
        s.trim();
        if (s == "READY") return;
      }
    }
  }
}

void setup() {
  // put your setup code here, to run once:
  Serial.begin(115200);
  Serial.setTimeout(50);

  pinMode(2, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(2), LimitSW0, FALLING);

  pinMode(3, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(3), LimitSW1, FALLING);

  CRservo.attach(4, 900, 2100);
  L1servo.attach(5, 900, 2100);
  L2servo.attach(6, 900, 2100);

  pinMode(7, OUTPUT); // upper LED configuration
  digitalWrite(7,HIGH); // Turn off LED

  pinMode(8, OUTPUT); // lower LED configuration
  digitalWrite(8,HIGH); // Turn off LED

  //turn off builtin LED
  digitalWrite(LED_BUILTIN, LOW);  

  pinMode(9, INPUT_PULLUP);
  
  CRservo.write(90);  //start with CR servo not moving.
  
  pinMode(LED_BUILTIN, OUTPUT);

  //The arm should be attacked so that in the initial (centered) position it is at about 45deg
  //From there, a bigger number is more clockwise rotation (Hitec standard) so that would be farther off the deck

  L1servo.write(initialL1val);
  L2servo.write(initialL2val);

  if (USE_CAMERA) {
    waitForPC();   // ir_capture.py must be running
    Serial.println("connected; press the D9 switch to start");
  }
}

void LimitSW0() {
  //this is the CCW switch interrupt, so set the servo rotation to CW
  CRservo.write(175);
  CRmotion = CW;
}

void LimitSW1() {
  //this is the CW switch interrupt, so set the servo rotation to CCW
  CRservo.write(5);
  CRmotion = CCW;
}

void loop() {
  // put your main code here, to run repeatedly:

  //start by waiting for pin 9 switch to be hit manually
  while (digitalRead(9) == HIGH) {
  // Do nothing, just wait
  }
  startRun();   // new run folder on the PC for this run's images

  // start moving counter clockwise.
  CRservo.write(175);
  CRmotion = CW;
  
  while (CRmotion == CW) {
    //do nothing, wait to hit CW limit switch
  }

  //start inspection, the CR servo should be rotating clockwise now due to ISR

  delay(CRDelay1);   //first delay, sets the CR position 
  CRservo.write(90);  //stop the CR servo;
  //CRmotion = still;   // this is the correct value, but I don't need to maintain this variable.
  delay(400);
  CRservo.write(90);  //stop again
  CRval = CRDelay1;   //this is the first CR position.


  // dark frame: all LEDs off, for background subtraction
  if (TAKE_DARK_FRAME) {
    delay(200);
    snprintf(tag, sizeof(tag), "CR%d_dark", CRindex);
    snap(tag);
  }

  for (CRindex = 0; CRindex < CRindexmax; CRindex++) {
 
  //===============snapshot with L1
  
  //turn on LED if used
  if (L1indexmax > 0) {
    digitalWrite(LED_BUILTIN, HIGH); 
    digitalWrite(7,LOW);  //Turn on the upper LED (relay set to active low)
  }

  L1val = L1min; 
     
  for (L1index = 0; L1index < L1indexmax; L1index++) {
    L1servo.write(L1val);
    if (USE_CAMERA) {
      delay(L1index == 0 ? SETTLE_FIRST_MS : SETTLE_MS);   // let the arm settle
      snprintf(tag, sizeof(tag), "CR%d_L1_%d", CRval, L1val);
      snap(tag);                                           // waits until the picture is saved
    } else {
      delay(LDelay);
    }
    L1val = L1val+L1step;
  }

  //turn off LEDs
  digitalWrite(LED_BUILTIN, LOW);  
  digitalWrite(7,HIGH);  //Turn on the upper LED (relay set to active low)
  L1servo.write(initialL1val); //park L1 again

  //===============snapshot with L2

  //turn on LED if used
  if (L2indexmax>0) {
    digitalWrite(LED_BUILTIN, HIGH); 
    digitalWrite(8,LOW);  //Turn on the lower LED (relay set to active low)
  }    
  
  L2val = L2min; 
     
  for (L2index = 0; L2index < L2indexmax; L2index++) {
    L2servo.write(L2val);
    if (USE_CAMERA) {
      delay(L2index == 0 ? SETTLE_FIRST_MS : SETTLE_MS);   // let the arm settle
      snprintf(tag, sizeof(tag), "CR%d_L2_%d", CRval, L2val);
      snap(tag);                                           // waits until the picture is saved
    } else {
      delay(LDelay);
    }
      
    L2val = L2val+L2step;
  }

  //turn off LEDs
  digitalWrite(LED_BUILTIN, LOW);  
  digitalWrite(8,HIGH);  //Turn on the upper LED (relay set to active low)
  L2servo.write(initialL2val);  //park L2 servo

  //  //move clockwise one increment
  CRservo.write(5);   //move counterclockwise a little bit more
  delay(CRDelay2);  //delay to set the CR distance between array steps
  CRservo.write(90);  //stop movement
  CRval = CRval + CRDelay2;  //update CRval

  }
 

  //inspection finished, turn off light and park servos

  digitalWrite(LED_BUILTIN, LOW);  //turn off the yellow LED on the Arduino.
  digitalWrite(7,HIGH);  //Turn off the upper 1050nm LED
  digitalWrite(8,HIGH);  //Turn off the upper 1050nm LED

  L1servo.write(initialL1val);  //park L1 servo at the intial value.
  L2servo.write(initialL2val);  //park L2 servo at the intial value.
  CRservo.write(90);     //stop the motion of the CR servo.
  CRmotion = still;
  if (USE_CAMERA) Serial.println("run finished; press the D9 switch for another run");

}
