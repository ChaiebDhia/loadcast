# One-page brief (plain language)

**The question.** A facility manager wants tomorrow's hourly electricity use for a building, a
believable *range* around it, and a warning if tomorrow is likely to be a day of unusually high
demand.

**What was done.** Four forecasting methods were tested on 150 real buildings (offices, labs,
schools, dormitories) using their own recorded history. Each building's year was cut in time order:
fit on the first part, set the uncertainty on the next, and score on the last part, which no method
saw.

**What was found.**
* **Typical error is about a quarter of the building's usual load** (24 to 28 % depending on the
  method). **No method wins everywhere.** The simplest rule, "same hour last week", is about as good
  as the best model on average. Picking the method per building using only earlier data did a little
  better (23.6 %), but that comparison was added after seeing early results, so treat it as a lead.
* **The range matters more than the single number.** A standard method that promised a 90 % range
  actually captured the real value 84.5 % of the time. A version that keeps re-checking its own
  recent errors captured 88.8 %.
* **Weather forecast errors up to 3 degrees C cost little on average** (about 0.6 points), though
  real forecast errors behave less nicely than the random noise used here.
* **Peak-day warnings are informative but overconfident.** They beat both "always predict the usual
  rate" and a hard yes/no threshold. But when the tool said "70 % likely", peaks happened about 45 %
  of the time.

**What this cannot tell you.** Only one year per building was available, so it says little about
other seasons or years. It uses recorded weather instead of a real forecast, and the models were
never retrained. The warnings are not ready to drive decisions on their own.

**Next step.** Make the peak-day warnings re-check themselves like the ranges do, and test on two
years of data.
