#!/usr/bin/env python3
"""
Detaljeret analyse: Neutral vs Juridisk Decomposition Prompt
"""

def analyze_decomposition_approaches():
    """Analyse forskelle mellem neutral og juridisk tilgang"""
    
    print("🔍 DETALJERET ANALYSE: NEUTRAL VS JURIDISK PROMPT")
    print("=" * 70)
    
    # Resultater fra tests
    results = {
        'Udstationering': {
            'juridisk_prompt': {
                'subqueries': [
                    'Hvordan defineres skattepligt for en dansk skatteborger, der arbejder i udlandet?',
                    'Hvilke bestemmelser regulerer beskatningen af lejeindtægter fra udlejning af helårsbolig?', 
                    'Hvordan påvirker reglerne om bundfradrag og dobbeltbeskatning?'
                ],
                'hit_rate': 83,
                'approach': 'Specifik reference til lovgivning'
            },
            'neutral_prompt': {
                'subqueries': [
                    'Hvordan beskattes en dansk skatteborgers løn, når vedkommende arbejder i udlandet?',
                    'Hvordan beskattes lejeindtægt fra udlejning af en helårsbolig i Danmark?',
                    'Er der mulighed for at opnå bundfradrag ved udlejning af en helårsbolig?',
                    'Hvordan påvirker udstationering til udlandet en dansk skatteborgers skattepligt?'
                ],
                'hit_rate': 100,
                'approach': 'Generiske, naturlige spørgsmål'
            }
        },
        'Aktieoptioner': {
            'juridisk_prompt': {
                'subqueries': [
                    'Hvordan defineres og beskattes aktieoptioner som lønvederlag?',
                    'Hvilke betingelser gælder for anvendelse af reglerne om medarbejderaktier?',
                    'Hvordan beskattes gevinster ved udnyttelse af aktieoptioner?'
                ],
                'hit_rate': 36,
                'approach': 'Fokus på specifikke juridiske aspekter'
            },
            'neutral_prompt': {
                'subqueries': [
                    'Hvordan beskattes gevinsten fra udnyttelse af aktieoptioner modtaget som aflønning?',
                    'Hvilke betingelser skal være opfyldt for at anvende reglerne om medarbejderaktier?',
                    'Hvordan påvirker en markant stigning i aktiekursen beskatningen af aktieoptioner?'
                ],
                'hit_rate': 33,
                'approach': 'Naturligt sprog, fokus på scenarie'
            }
        }
    }
    
    # Analyse af styrker og svagheder
    print("📊 KOMPARATIV ANALYSE")
    print("-" * 40)
    
    for case_name, case_data in results.items():
        print(f"\n🔍 {case_name.upper()}:")
        
        juridisk = case_data['juridisk_prompt']
        neutral = case_data['neutral_prompt']
        
        print(f"  Juridisk tilgang: {juridisk['hit_rate']}% hit rate ({len(juridisk['subqueries'])} spørgsmål)")
        print(f"  Neutral tilgang:  {neutral['hit_rate']}% hit rate ({len(neutral['subqueries'])} spørgsmål)")
        
        if neutral['hit_rate'] > juridisk['hit_rate']:
            improvement = neutral['hit_rate'] - juridisk['hit_rate']
            print(f"  ✅ Neutral tilgang +{improvement}% bedre")
        elif juridisk['hit_rate'] > neutral['hit_rate']:
            improvement = juridisk['hit_rate'] - neutral['hit_rate']
            print(f"  ⚠️ Juridisk tilgang +{improvement}% bedre")
        else:
            print(f"  ⚖️ Samme performance")
    
    print(f"\n🎯 OVERORDNEDE OBSERVATIONER")
    print("-" * 30)
    
    print("\n✅ NEUTRAL PROMPT STYRKER:")
    print("  • Høj performance på komplekse multi-aspekt cases (Udstationering: 100%)")
    print("  • Genererer flere, mere specifikke delspørgsmål")
    print("  • Naturligt sprog gør spørgsmål mere søgbare")
    print("  • Undgår forudindtagethed om specifikke lovparagraffer")
    print("  • Bedre til at fange nuancer i komplekse scenarier")
    
    print("\n⚠️ NEUTRAL PROMPT SVAGHEDER:")
    print("  • Lidt lavere performance på simple cases (Aktieoptioner: 33% vs 36%)")
    print("  • Kan generere flere spørgsmål end nødvendigt")
    print("  • Mindre præcis juridisk terminologi")
    
    print("\n🔍 JURIDISK PROMPT STYRKER:")
    print("  • Direkte fokus på juridiske aspekter")
    print("  • Færre, mere koncise spørgsmål")
    print("  • Klar juridisk terminologi")
    
    print("\n❌ JURIDISK PROMPT SVAGHEDER:")
    print("  • Lavere performance på komplekse multi-aspekt cases")
    print("  • Risiko for at misse nuancer")
    print("  • Kan være for snæver i fokus")
    
    print(f"\n🚀 ANBEFALING")
    print("-" * 15)
    
    # Beregn gennemsnit
    juridisk_avg = (83 + 36) / 2
    neutral_avg = (100 + 33) / 2
    
    print(f"Gennemsnitlig performance:")
    print(f"  Juridisk prompt: {juridisk_avg:.0f}%")
    print(f"  Neutral prompt:  {neutral_avg:.0f}%")
    
    if neutral_avg > juridisk_avg:
        improvement = neutral_avg - juridisk_avg
        print(f"\n🎉 ANBEFALING: Brug NEUTRAL PROMPT")
        print(f"   Grund: +{improvement:.0f}% bedre gennemsnitlig performance")
        print(f"   Især stærk på komplekse multi-aspekt cases")
    else:
        print(f"\n⚖️ Begge tilgange har fordele i forskellige situationer")
    
    print(f"\n📋 IMPLEMENTERING:")
    print("  • Neutral prompt som default for komplekse queries")
    print("  • Kan kombinere: Start neutral, refiner juridisk hvis nødvendigt")
    print("  • Overvej adaptive prompt baseret på query kompleksitet")
    
    # Viser faktiske subqueries for sammenligning
    print(f"\n📝 EKSEMPEL SAMMENLIGNING - UDSTATIONERING")
    print("-" * 50)
    
    print("JURIDISK PROMPT (3 spørgsmål, 83% hit rate):")
    for i, sq in enumerate(results['Udstationering']['juridisk_prompt']['subqueries'], 1):
        print(f"  {i}. {sq}")
    
    print("\nNEUTRAL PROMPT (4 spørgsmål, 100% hit rate):")
    for i, sq in enumerate(results['Udstationering']['neutral_prompt']['subqueries'], 1):
        print(f"  {i}. {sq}")
    
    print("\n💡 KONKLUSION:")
    print("Den neutrale tilgang genererer mere naturlige, søgbare spørgsmål")
    print("der fanger flere nuancer og giver bedre performance på komplekse cases.")

if __name__ == "__main__":
    analyze_decomposition_approaches() 