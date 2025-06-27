#!/usr/bin/env python3
"""
JAILA RAG SYSTEM CLEANUP IMPLEMENTATION
=====================================
Systematisk fjernelse af redundante scripts og oprydning af kodebase
"""

import os
import shutil
import json
from pathlib import Path
from datetime import datetime

class JAILACleanupManager:
    """Manages systematic cleanup of JAILA RAG codebase"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.backup_dir = self.project_root / f"backup_before_cleanup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.cleanup_log = []
        
    def log_action(self, action: str, details: str = ""):
        """Log cleanup actions"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {action}: {details}"
        self.cleanup_log.append(log_entry)
        print(f"✅ {log_entry}")
    
    def create_backup(self):
        """Create complete backup before cleanup"""
        print("🔄 Creating backup of entire codebase...")
        
        # Create backup directory
        self.backup_dir.mkdir(exist_ok=True)
        
        # Files to backup (all important files)
        important_files = [
            "ai_agent_terminal.py",
            "main.py",
            "core/",
            "utils/",
            "chunker/",
            "embeding-import/",
            "*.bat",
            "*.md",
            "*.json"
        ]
        
        try:
            # Copy entire project (excluding .git)
            for item in self.project_root.iterdir():
                if item.name != '.git' and item.name != '__pycache__':
                    if item.is_dir():
                        shutil.copytree(item, self.backup_dir / item.name, ignore=shutil.ignore_patterns('__pycache__'))
                    else:
                        shutil.copy2(item, self.backup_dir)
                        
            self.log_action("BACKUP_CREATED", f"Complete backup in {self.backup_dir}")
            return True
            
        except Exception as e:
            print(f"❌ Backup failed: {e}")
            return False
    
    def phase_1_safe_deletions(self):
        """Phase 1: Delete definitely redundant files"""
        print("\n🗑️ PHASE 1: Safe deletions of redundant scripts...")
        
        # Duplikerede AI-Agent terminals
        duplicate_terminals = [
            "ai_agent_terminal_enhanced.py",
            "ai_agent_terminal_phase5a_fix.py", 
            "ai_agent_terminal_backup_before_phase5a_fix.py"
        ]
        
        # Massive test suites (allerede gennemført)
        old_test_suites = [
            "comprehensive_phase_5a_test.py",
            "REAL_comprehensive_phase_5a_test.py", 
            "TRULY_DETAILED_phase_5a_test.py"
        ]
        
        # Debug scripts (ikke længere nødvendige)
        debug_scripts = [
            "debug_llm_calls.py",
            "diagnose_agent_controller_interface.py",
            "diagnose_33a_search_problem.py", 
            "diagnose_fallback_mode.py"
        ]
        
        # Fix scripts (allerede anvendt)
        applied_fixes = [
            "fix_gpt4_models.py",
            "apply_correct_regex_fix.py",
            "fix_regex_33a.py",
            "test_33a_fix_final.py",
            "test_openai_api_fix_final.py"
        ]
        
        # Test scripts (ad-hoc tests gennemført)
        old_tests = [
            "test_exact_ai_agent_flow.py",
            "test_agent_controller_llm.py", 
            "test_mock_agent_controller.py",
            "test_phase_5a_direct.py",
            "test_phase_5a_simple.py",
            "test_fixed_phase_5a.py",
            "quick_openai_test.py",
            "quick_phase_5a_test.py"
        ]
        
        # Quick scripts (ad-hoc utilities)
        quick_scripts = [
            "quick_33a_test.py",
            "quick_33a_check.py", 
            "get_real_33a.py",
            "monitor_phase_5a.py"
        ]
        
        all_deletions = (
            duplicate_terminals + 
            old_test_suites + 
            debug_scripts + 
            applied_fixes + 
            old_tests + 
            quick_scripts
        )
        
        deleted_count = 0
        total_size_saved = 0
        
        for file_name in all_deletions:
            file_path = self.project_root / file_name
            if file_path.exists():
                file_size = file_path.stat().st_size
                total_size_saved += file_size
                file_path.unlink()
                deleted_count += 1
                self.log_action("DELETED", f"{file_name} ({file_size} bytes)")
            else:
                self.log_action("NOT_FOUND", file_name)
        
        print(f"\n📊 Phase 1 Results:")
        print(f"   Files deleted: {deleted_count}")
        print(f"   Total size saved: {total_size_saved / 1024:.1f} KB")
        
        return deleted_count, total_size_saved
    
    def phase_2_testing_cleanup(self):
        """Phase 2: Aggressive cleanup of testing directory"""
        print("\n🧹 PHASE 2: Testing directory cleanup...")
        
        testing_dir = self.project_root / "testing"
        if not testing_dir.exists():
            print("   No testing directory found")
            return 0, 0
            
        # Preserve essential testing framework
        essential_files = [
            "testing/test_framework/",
            "testing/README.md"
        ]
        
        # Create temporary preservation
        temp_preserve = self.project_root / "temp_preserve_testing"
        temp_preserve.mkdir(exist_ok=True)
        
        # Preserve essential files
        for essential in essential_files:
            essential_path = self.project_root / essential
            if essential_path.exists():
                if essential_path.is_dir():
                    shutil.copytree(essential_path, temp_preserve / essential_path.name)
                else:
                    shutil.copy2(essential_path, temp_preserve)
                self.log_action("PRESERVED", essential)
        
        # Calculate size before deletion
        total_size = sum(f.stat().st_size for f in testing_dir.rglob('*') if f.is_file())
        file_count = len(list(testing_dir.rglob('*')))
        
        # Remove entire testing directory
        shutil.rmtree(testing_dir)
        self.log_action("DELETED_DIR", f"testing/ ({file_count} files, {total_size / 1024:.1f} KB)")
        
        # Recreate with essentials only
        testing_dir.mkdir()
        if temp_preserve.exists():
            for item in temp_preserve.iterdir():
                if item.is_dir():
                    shutil.copytree(item, testing_dir / item.name)
                else:
                    shutil.copy2(item, testing_dir)
            shutil.rmtree(temp_preserve)
            self.log_action("RECREATED", "testing/ with essentials only")
        
        return file_count, total_size
    
    def phase_3_batch_files_cleanup(self):
        """Phase 3: Consolidate batch files"""
        print("\n📁 PHASE 3: Batch files consolidation...")
        
        # Keep only essential batch files
        essential_batch = [
            "start_ai_agent.bat"
        ]
        
        # Remove redundant batch files
        redundant_batch = [
            "start_ai_agent_fast.bat",
            "run_jaila_agent.bat", 
            "run_agent.bat",
            "consolidate.bat",
            "consolidate_sessions.bat",
            "consolidate_latest.bat"
        ]
        
        deleted_count = 0
        for batch_file in redundant_batch:
            file_path = self.project_root / batch_file
            if file_path.exists():
                file_path.unlink()
                deleted_count += 1
                self.log_action("DELETED", batch_file)
        
        return deleted_count
    
    def phase_4_documentation_consolidation(self):
        """Phase 4: Consolidate scattered documentation"""
        print("\n📚 PHASE 4: Documentation consolidation...")
        
        # Create docs directory if it doesn't exist
        docs_dir = self.project_root / "docs"
        docs_dir.mkdir(exist_ok=True)
        
        # Move scattered .md files to docs/
        scattered_docs = []
        for md_file in self.project_root.glob("*.md"):
            if md_file.name not in ["README.md"]:  # Keep main README
                scattered_docs.append(md_file)
        
        moved_count = 0
        for doc_file in scattered_docs:
            target = docs_dir / doc_file.name
            shutil.move(doc_file, target)
            moved_count += 1
            self.log_action("MOVED", f"{doc_file.name} -> docs/")
        
        return moved_count
    
    def verify_core_functionality(self):
        """Verify that core functionality still works after cleanup"""
        print("\n🔍 VERIFYING CORE FUNCTIONALITY...")
        
        # Check critical files exist
        critical_files = [
            "ai_agent_terminal.py",
            "main.py", 
            "core/ai_agent/",
            "core/rag_system/",
            "start_ai_agent.bat"
        ]
        
        all_good = True
        for critical in critical_files:
            path = self.project_root / critical
            if path.exists():
                self.log_action("VERIFIED", f"{critical} exists")
            else:
                print(f"❌ CRITICAL: {critical} missing!")
                all_good = False
        
        # Try basic import test
        try:
            import sys
            sys.path.insert(0, str(self.project_root))
            
            # Test basic imports
            from core.ai_agent.agents.agent_controller import AgentController
            self.log_action("VERIFIED", "AgentController import successful")
            
            from core.rag_system.simple_rag import SimpleRAG
            self.log_action("VERIFIED", "SimpleRAG import successful")
            
        except Exception as e:
            print(f"❌ IMPORT FAILED: {e}")
            all_good = False
        
        return all_good
    
    def generate_cleanup_report(self):
        """Generate comprehensive cleanup report"""
        report_path = self.project_root / "CLEANUP_REPORT.md"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# JAILA RAG CLEANUP REPORT\n\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Backup Location:** {self.backup_dir}\n\n")
            
            f.write("## Actions Performed\n\n")
            for log_entry in self.cleanup_log:
                f.write(f"- {log_entry}\n")
            
            f.write("\n## Next Steps\n\n")
            f.write("1. Test AI-Agent Terminal: `python ai_agent_terminal.py`\n")
            f.write("2. Test main system: `python main.py`\n") 
            f.write("3. Run batch file: `start_ai_agent.bat`\n")
            f.write("4. If issues arise, restore from backup\n")
        
        self.log_action("GENERATED", f"Cleanup report: {report_path}")
    
    def run_complete_cleanup(self):
        """Run the complete cleanup process"""
        print("🚀 JAILA RAG SYSTEM CLEANUP STARTED")
        print("=" * 50)
        
        # Step 1: Create backup
        if not self.create_backup():
            print("❌ Backup failed - aborting cleanup")
            return False
        
        # Step 2: Phase 1 - Safe deletions
        deleted_1, size_1 = self.phase_1_safe_deletions()
        
        # Step 3: Phase 2 - Testing cleanup  
        deleted_2, size_2 = self.phase_2_testing_cleanup()
        
        # Step 4: Phase 3 - Batch files
        deleted_3 = self.phase_3_batch_files_cleanup()
        
        # Step 5: Phase 4 - Documentation
        moved_docs = self.phase_4_documentation_consolidation()
        
        # Step 6: Verification
        if not self.verify_core_functionality():
            print("❌ Core functionality check failed!")
            print(f"🔙 Restore from backup: {self.backup_dir}")
            return False
        
        # Step 7: Generate report
        self.generate_cleanup_report()
        
        # Summary
        total_deleted = deleted_1 + deleted_2 + deleted_3
        total_size_saved = (size_1 + size_2) / 1024
        
        print("\n🎉 CLEANUP COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print(f"📊 SUMMARY:")
        print(f"   Files deleted: {total_deleted}")
        print(f"   Total size saved: {total_size_saved:.1f} KB")
        print(f"   Documentation moved: {moved_docs}")
        print(f"   Backup location: {self.backup_dir}")
        print(f"\n✅ Core functionality verified")
        print(f"📄 Detailed report: CLEANUP_REPORT.md")
        
        return True

def main():
    """Run the cleanup process"""
    print("⚠️  JAILA RAG SYSTEM CLEANUP")
    print("This will permanently delete redundant files.")
    print("A complete backup will be created first.")
    
    response = input("\nProceed with cleanup? (yes/no): ").lower().strip()
    
    if response in ['yes', 'y']:
        cleanup_manager = JAILACleanupManager()
        success = cleanup_manager.run_complete_cleanup()
        
        if success:
            print("\n🚀 READY FOR TESTING:")
            print("   python ai_agent_terminal.py")
        else:
            print("\n❌ Cleanup failed - check backup for restore")
            
    else:
        print("🛑 Cleanup cancelled")

if __name__ == "__main__":
    main() 