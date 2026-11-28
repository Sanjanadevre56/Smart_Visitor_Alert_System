/*
  SMART VISITOR ALERT - Arduino UNO
  Passive buzzer signal: D8

  Serial commands (newline terminated):
    K = known visitor: two short beeps, then silence
    U = unknown visitor: repeating three-long-beep alarm
    N = stop buzzer

  Serial responses:
    ACK:KNOWN
    ACK:UNKNOWN
    ACK:STOPPED

  The loop is non-blocking; serial commands remain responsive during alarm.
*/

const byte BUZZER_PIN = 8;

struct BeepStep {
  unsigned int frequency;       // 0 means silence
  unsigned long durationMs;
};

const BeepStep knownPattern[] = {
  {1000, 150},
  {0, 120},
  {1000, 150}
};

const BeepStep unknownPattern[] = {
  {1800, 350},
  {0, 150},
  {1800, 350},
  {0, 150},
  {1800, 350},
  {0, 250}
};

const byte KNOWN_STEPS = sizeof(knownPattern) / sizeof(knownPattern[0]);
const byte UNKNOWN_STEPS = sizeof(unknownPattern) / sizeof(unknownPattern[0]);

enum AlarmMode { ALARM_OFF, ALARM_KNOWN_ONCE, ALARM_UNKNOWN_REPEAT };
AlarmMode alarmMode = ALARM_OFF;

const BeepStep* activePattern = NULL;
byte patternLength = 0;
byte currentStep = 0;
unsigned long stepStartedAt = 0;

char commandBuffer[16];
byte commandLength = 0;

void playCurrentStep() {
  if (activePattern == NULL || currentStep >= patternLength) {
    noTone(BUZZER_PIN);
    return;
  }

  if (activePattern[currentStep].frequency == 0) {
    noTone(BUZZER_PIN);
  } else {
    tone(BUZZER_PIN, activePattern[currentStep].frequency);
  }

  stepStartedAt = millis();
}

void startKnownAlarm() {
  alarmMode = ALARM_KNOWN_ONCE;
  activePattern = knownPattern;
  patternLength = KNOWN_STEPS;
  currentStep = 0;
  playCurrentStep();
  Serial.println(F("ACK:KNOWN"));
}

void startUnknownAlarm() {
  alarmMode = ALARM_UNKNOWN_REPEAT;
  activePattern = unknownPattern;
  patternLength = UNKNOWN_STEPS;
  currentStep = 0;
  playCurrentStep();
  Serial.println(F("ACK:UNKNOWN"));
}

void stopAlarm() {
  noTone(BUZZER_PIN);
  alarmMode = ALARM_OFF;
  activePattern = NULL;
  patternLength = 0;
  currentStep = 0;
  Serial.println(F("ACK:STOPPED"));
}

void processCommand(const char* command) {
  if (strcmp(command, "K") == 0) {
    startKnownAlarm();
  } else if (strcmp(command, "U") == 0) {
    startUnknownAlarm();
  } else if (strcmp(command, "N") == 0) {
    stopAlarm();
  } else {
    Serial.print(F("ERR:UNKNOWN_COMMAND:"));
    Serial.println(command);
  }
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n' || c == '\r') {
      if (commandLength > 0) {
        commandBuffer[commandLength] = '\0';
        processCommand(commandBuffer);
        commandLength = 0;
      }
    } else if (commandLength < sizeof(commandBuffer) - 1) {
      commandBuffer[commandLength++] = c;
    } else {
      commandLength = 0;
      Serial.println(F("ERR:COMMAND_TOO_LONG"));
    }
  }
}

void updateAlarm() {
  if (alarmMode == ALARM_OFF || activePattern == NULL) {
    return;
  }

  unsigned long now = millis();
  if (now - stepStartedAt < activePattern[currentStep].durationMs) {
    return;
  }

  currentStep++;

  if (currentStep >= patternLength) {
    if (alarmMode == ALARM_UNKNOWN_REPEAT) {
      currentStep = 0;  // Repeat until K or N arrives.
    } else {
      stopAlarm();
      return;
    }
  }

  playCurrentStep();
}

void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  noTone(BUZZER_PIN);
  Serial.begin(9600);
  Serial.println(F("READY:SMART_VISITOR_ALERT"));
}

void loop() {
  readSerialCommands();
  updateAlarm();
}
