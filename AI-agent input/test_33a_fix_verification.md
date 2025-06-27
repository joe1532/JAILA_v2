# Final § 33A Fix Test

**Spørgsmål:** 
Peter Jensen har boet i udlandet i 5 år og flytter tilbage til Danmark. Han har aktier i et amerikansk selskab som han solgte sidste år med gevinst. Kan han få udlandslempelse efter ligningslovens § 33A?

**Forventet svar:** 
Systemet skal nu korrekt identificere og analysere § 33A (udlandslempelse for lønindkomst) og IKKE § 33 (generel kreditlempelse).

**Test formål:**
- Verificere at regex fix virker
- Bekræfte at Phase 5A nu finder § 33A regler
- Sikre at svaret handler om § 33A, ikke § 33
