import pygame
import math
import time


class TournamentUI:
    def __init__(self, strategies):
        pygame.init()
        self.W, self.H = 1400, 900
        self.display = pygame.display.set_mode((self.W, self.H))
        pygame.display.set_caption("Iterated Prisoner's Dilemma Tournament")
        
        self.font_tiny = pygame.font.SysFont('arial', 11)
        self.font_small = pygame.font.SysFont('arial', 14)
        self.font_medium = pygame.font.SysFont('arial', 18)
        self.font_large = pygame.font.SysFont('arial', 24, bold=True)
        self.font_title = pygame.font.SysFont('arial', 32, bold=True)
        
        self.clock = pygame.time.Clock()
        
        # Black theme colors
        self.bg_color = (0, 0, 0)
        self.node_color = (70, 130, 255)
        self.text_color = (220, 220, 220)
        self.panel_color = (20, 20, 20)
        self.border_color = (50, 50, 50)
        self.highlight_color = (100, 200, 255)
        self.slider_color = (100, 100, 100)
        self.slider_handle_color = (255, 100, 100)
        self.gold_color = (255, 215, 0)
        self.silver_color = (192, 192, 192)
        self.bronze_color = (205, 127, 50)
        
        self.positions = {}
        self.center = (self.W//2 - 100, self.H//2)
        
        # Calculate circular layout
        n = len(strategies)
        radius = 300
        for i, strat in enumerate(strategies):
            angle = 2*math.pi * i/n - math.pi/2  # Start from top
            x = self.center[0] + radius * math.cos(angle)
            y = self.center[1] + radius * math.sin(angle)
            self.positions[strat.name()] = (int(x), int(y))
        
        # Track metrics
        self.total_matches = 0
        self.current_match = 0
        self.match_history = []
        
        # Speed control slider
        self.speed_multiplier = 1.0
        self.slider_x = 50
        self.slider_y = self.H - 120
        self.slider_width = 300
        self.slider_height = 10
        self.slider_dragging = False
        self.frames_to_skip = 0
        
        # Win statistics (to be updated externally)
        self.first_place_count = 0
        self.top3_count = 0
        self.total_tournaments = 0
        self.strategy_wins = {}  # Track wins per strategy

    def update_win_stats(self, agent_rank, winner_name, total_tournaments):
        """Update win statistics - call this after each tournament"""
        self.total_tournaments = total_tournaments
        
        if agent_rank == 1:
            self.first_place_count += 1
        if agent_rank <= 3:
            self.top3_count += 1
        
        # Track winner
        if winner_name not in self.strategy_wins:
            self.strategy_wins[winner_name] = 0
        self.strategy_wins[winner_name] += 1

    def handle_speed_slider(self, mouse_pos, mouse_pressed):
        """Handle slider interaction"""
        mx, my = mouse_pos
        
        slider_rect = pygame.Rect(self.slider_x, self.slider_y - 10, 
                                  self.slider_width, self.slider_height + 20)
        
        if mouse_pressed and slider_rect.collidepoint(mx, my):
            self.slider_dragging = True
        
        if not mouse_pressed:
            self.slider_dragging = False
        
        if self.slider_dragging:
            relative_pos = (mx - self.slider_x) / self.slider_width
            relative_pos = max(0, min(1, relative_pos))
            
            if relative_pos < 0.5:
                self.speed_multiplier = 0.1 + (relative_pos * 2) * 0.9
            else:
                self.speed_multiplier = 1.0 + ((relative_pos - 0.5) * 2) * 9.0
            
            if self.speed_multiplier > 1.0:
                self.frames_to_skip = int(self.speed_multiplier - 1)
            else:
                self.frames_to_skip = 0

    def draw_speed_slider(self):
        """Draw the speed control slider"""
        pygame.draw.rect(self.display, self.slider_color, 
                        (self.slider_x, self.slider_y, self.slider_width, self.slider_height))
        pygame.draw.rect(self.display, self.border_color, 
                        (self.slider_x, self.slider_y, self.slider_width, self.slider_height), 2)
        
        if self.speed_multiplier <= 1.0:
            relative_pos = (self.speed_multiplier - 0.1) / 0.9 * 0.5
        else:
            relative_pos = 0.5 + ((self.speed_multiplier - 1.0) / 9.0 * 0.5)
        
        handle_x = int(self.slider_x + relative_pos * self.slider_width)
        
        pygame.draw.circle(self.display, self.slider_handle_color, 
                          (handle_x, self.slider_y + self.slider_height//2), 12)
        pygame.draw.circle(self.display, (255, 255, 255), 
                          (handle_x, self.slider_y + self.slider_height//2), 12, 2)
        
        speed_label = self.font_medium.render("Speed Control", True, self.text_color)
        self.display.blit(speed_label, (self.slider_x, self.slider_y - 35))
        
        if self.speed_multiplier < 1.0:
            speed_text = f"{self.speed_multiplier:.1f}x (Slower)"
        elif self.speed_multiplier == 1.0:
            speed_text = "1.0x (Normal)"
        else:
            speed_text = f"{self.speed_multiplier:.1f}x (Faster)"
        
        speed_value = self.font_small.render(speed_text, True, self.highlight_color)
        self.display.blit(speed_value, (self.slider_x + self.slider_width + 20, self.slider_y - 5))
        
        markers = [
            (0.0, "0.1x"),
            (0.5, "1x"),
            (1.0, "10x")
        ]
        for pos, label in markers:
            x = self.slider_x + int(pos * self.slider_width)
            pygame.draw.line(self.display, self.border_color, 
                           (x, self.slider_y + self.slider_height), 
                           (x, self.slider_y + self.slider_height + 5), 2)
            marker_text = self.font_tiny.render(label, True, (150, 150, 150))
            self.display.blit(marker_text, (x - marker_text.get_width()//2, 
                                           self.slider_y + self.slider_height + 8))

    def draw_frame(self, results, pair=None, moveA=None, moveB=None, agent=None, tournament_num=None, frame_counter=0):
        mouse_pressed = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
            if event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pressed = True
        
        mouse_pos = pygame.mouse.get_pos()
        mouse_buttons = pygame.mouse.get_pressed()
        self.handle_speed_slider(mouse_pos, mouse_buttons[0])
        
        if self.speed_multiplier > 1.0 and frame_counter % (int(self.speed_multiplier) + 1) != 0:
            return
        
        self.display.fill(self.bg_color)
        
        if pair and moveA and moveB:
            a, b = pair
            posA = self.positions[a]
            posB = self.positions[b]
            
            if (moveA, moveB) == ('C', 'C'):
                color = (0, 255, 100)
            elif (moveA, moveB) == ('D', 'D'):
                color = (255, 50, 50)
            else:
                color = (255, 200, 0)
            
            pygame.draw.line(self.display, color, posA, posB, 4)
            
            mid_x, mid_y = (posA[0] + posB[0])//2, (posA[1] + posB[1])//2
            label = self.font_small.render(f"{moveA} vs {moveB}", True, color)
            pygame.draw.rect(self.display, self.bg_color, 
                           (mid_x - label.get_width()//2 - 4, mid_y - 10, 
                            label.get_width() + 8, 20))
            self.display.blit(label, (mid_x - label.get_width()//2, mid_y - 8))
        
        if results:
            min_score = min(results.values())
            max_score = max(results.values())
            score_range = max_score - min_score + 1e-6
        else:
            min_score, max_score, score_range = 0, 1, 1
        
        for name, score in results.items():
            x, y = self.positions[name]
            norm = (score - min_score) / score_range
            r = 20 + int(30 * norm)
            
            is_agent = agent and name == agent.name()
            node_col = self.highlight_color if is_agent else self.node_color
            
            if is_agent:
                pygame.draw.circle(self.display, (50, 100, 150), (x, y), r + 6, 2)
            
            pygame.draw.circle(self.display, node_col, (x, y), r)
            pygame.draw.circle(self.display, (255, 255, 255), (x, y), r, 2)
            
            text = self.font_small.render(name, True, self.text_color)
            self.display.blit(text, (x - text.get_width()//2, y + r + 6))
            
            score_text = self.font_tiny.render(f"{score}", True, (150, 150, 150))
            self.display.blit(score_text, (x - score_text.get_width()//2, y + r + 22))
        
        self._draw_metrics_panel(results, agent, tournament_num)
        self._draw_legend()
        self.draw_speed_slider()
        
        pygame.display.flip()
        
        target_fps = int(30 * max(0.5, min(2.0, self.speed_multiplier)))
        self.clock.tick(target_fps)

    def _draw_metrics_panel(self, results, agent, tournament_num):
        """Draw detailed metrics panel"""
        panel_x = self.W - 380
        panel_y = 20
        panel_w = 360
        panel_h = self.H - 40
        
        pygame.draw.rect(self.display, self.panel_color, (panel_x, panel_y, panel_w, panel_h))
        pygame.draw.rect(self.display, self.border_color, (panel_x, panel_y, panel_w, panel_h), 2)
        
        y = panel_y + 20
        
        if tournament_num:
            title = self.font_large.render(f"Tournament #{tournament_num}", True, self.highlight_color)
        else:
            title = self.font_large.render("Tournament Metrics", True, self.highlight_color)
        self.display.blit(title, (panel_x + 20, y))
        y += 50
        
        # Win Statistics Section
        if self.total_tournaments > 0:
            stats_title = self.font_medium.render("Win Statistics", True, self.gold_color)
            self.display.blit(stats_title, (panel_x + 20, y))
            y += 30
            
            win_rate = self.first_place_count / self.total_tournaments
            top3_rate = self.top3_count / self.total_tournaments
            
            win_stats = [
                ("🥇 1st Place:", f"{self.first_place_count}/{self.total_tournaments}", 
                 f"({win_rate:.1%})", self.gold_color),
                ("🏆 Top 3:", f"{self.top3_count}/{self.total_tournaments}", 
                 f"({top3_rate:.1%})", self.silver_color),
            ]
            
            for label, count, pct, color in win_stats:
                label_text = self.font_small.render(label, True, color)
                count_text = self.font_small.render(count, True, self.text_color)
                pct_text = self.font_small.render(pct, True, (150, 150, 150))
                
                self.display.blit(label_text, (panel_x + 25, y))
                self.display.blit(count_text, (panel_x + 160, y))
                self.display.blit(pct_text, (panel_x + 250, y))
                y += 25
            
            y += 20
            
            # Top 3 Most Successful Strategies
            most_wins_title = self.font_medium.render("Most Wins Overall", True, self.highlight_color)
            self.display.blit(most_wins_title, (panel_x + 20, y))
            y += 30
            
            sorted_winners = sorted(self.strategy_wins.items(), key=lambda x: -x[1])[:3]
            
            medal_colors = [self.gold_color, self.silver_color, self.bronze_color]
            medals = ["🥇", "🥈", "🥉"]
            
            for i, (strategy, wins) in enumerate(sorted_winners):
                medal = medals[i] if i < 3 else f"{i+1}."
                color = medal_colors[i] if i < 3 else self.text_color
                
                medal_text = self.font_small.render(medal, True, color)
                name_text = self.font_small.render(strategy[:15], True, color)
                wins_text = self.font_small.render(f"{wins}w", True, (150, 150, 150))
                
                self.display.blit(medal_text, (panel_x + 25, y))
                self.display.blit(name_text, (panel_x + 55, y))
                self.display.blit(wins_text, (panel_x + panel_w - 70, y))
                y += 25
            
            y += 20
        
        # Current Leaderboard
        leaderboard_title = self.font_medium.render("Current Rankings", True, self.text_color)
        self.display.blit(leaderboard_title, (panel_x + 20, y))
        y += 30
        
        sorted_results = sorted(results.items(), key=lambda x: -x[1])
        for i, (name, score) in enumerate(sorted_results, 1):
            is_agent = agent and name == agent.name()
            color = self.highlight_color if is_agent else self.text_color
            
            rank_text = self.font_small.render(f"{i}.", True, (100, 100, 100))
            name_text = self.font_small.render(name[:18], True, color)
            score_text = self.font_small.render(str(score), True, color)
            
            self.display.blit(rank_text, (panel_x + 20, y))
            self.display.blit(name_text, (panel_x + 45, y))
            self.display.blit(score_text, (panel_x + panel_w - 80, y))
            
            y += 25
        
        # Agent-specific metrics
        if agent:
            y += 30
            agent_title = self.font_medium.render("Learning Agent Stats", True, self.highlight_color)
            self.display.blit(agent_title, (panel_x + 20, y))
            y += 30
            
            stats = agent.get_stats()
            
            metrics = [
                ("Exploration (ε):", f"{stats['epsilon']:.4f}"),
                ("Cooperation Rate:", f"{stats['cooperation_rate']:.2%}"),
                ("States Explored:", f"{stats['states_explored']}"),
                ("Total Reward:", f"{stats['total_reward']:.0f}"),
            ]
            
            for label, value in metrics:
                label_text = self.font_small.render(label, True, (180, 180, 180))
                value_text = self.font_small.render(value, True, self.text_color)
                
                self.display.blit(label_text, (panel_x + 25, y))
                self.display.blit(value_text, (panel_x + panel_w - 100, y))
                y += 25
            
            y += 20
            bar_label = self.font_small.render("Action Distribution:", True, (180, 180, 180))
            self.display.blit(bar_label, (panel_x + 25, y))
            y += 25
            
            coop_rate = stats['cooperation_rate']
            bar_w = panel_w - 60
            bar_h = 30
            
            coop_w = int(bar_w * coop_rate)
            pygame.draw.rect(self.display, (0, 200, 100), 
                           (panel_x + 30, y, coop_w, bar_h))
            
            defect_w = bar_w - coop_w
            pygame.draw.rect(self.display, (200, 50, 50), 
                           (panel_x + 30 + coop_w, y, defect_w, bar_h))
            
            pygame.draw.rect(self.display, self.border_color, 
                           (panel_x + 30, y, bar_w, bar_h), 2)
            
            coop_label = self.font_tiny.render(f"C: {coop_rate:.1%}", True, (255, 255, 255))
            defect_label = self.font_tiny.render(f"D: {1-coop_rate:.1%}", True, (255, 255, 255))
            
            if coop_w > 50:
                self.display.blit(coop_label, (panel_x + 35, y + 8))
            if defect_w > 50:
                self.display.blit(defect_label, (panel_x + 30 + coop_w + 5, y + 8))

    def _draw_legend(self):
        """Draw outcome legend at the bottom"""
        legend_y = self.H - 60
        
        legend_items = [
            ("C vs C", (0, 255, 100), "Mutual Cooperation"),
            ("D vs D", (255, 50, 50), "Mutual Defection"),
            ("C vs D", (255, 200, 0), "Mixed Outcome"),
        ]
        
        x_start = 40
        for move, color, desc in legend_items:
            pygame.draw.line(self.display, color, (x_start, legend_y), (x_start + 40, legend_y), 4)
            
            move_text = self.font_small.render(move, True, color)
            desc_text = self.font_tiny.render(desc, True, (150, 150, 150))
            
            self.display.blit(move_text, (x_start + 50, legend_y - 8))
            self.display.blit(desc_text, (x_start + 50, legend_y + 8))
            
            x_start += 250

    def show_final_summary(self, results, strategy_descriptions, agent=None):
        """Display the top strategies and their details"""
        top_n = min(6, len(results))
        top_strategies = sorted(results.items(), key=lambda x: -x[1])[:top_n]
        
        self.display.fill(self.bg_color)
        
        title = self.font_title.render("🏁 Tournament Complete", True, self.highlight_color)
        self.display.blit(title, (self.W//2 - title.get_width()//2, 40))
        
        y = 120
        
        for i, (name, score) in enumerate(top_strategies, start=1):
            is_agent = agent and name == agent.name()
            
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            
            color = self.highlight_color if is_agent else (200, 220, 255)
            label = self.font_large.render(f"{medal} {name}  —  Score: {score}", True, color)
            self.display.blit(label, (80, y))
            y += 40
            
            desc = strategy_descriptions.get(name, "No description available.")
            lines = self.wrap_text(desc, 85)
            for line in lines:
                text = self.font_small.render(line, True, (180, 180, 180))
                self.display.blit(text, (100, y))
                y += 22
            
            y += 20
        
        if agent:
            y += 20
            stats_title = self.font_large.render("Learning Agent Final Stats", True, self.highlight_color)
            self.display.blit(stats_title, (80, y))
            y += 40
            
            stats = agent.get_stats()
            final_rank = [name for name, _ in top_strategies].index(agent.name()) + 1 if agent.name() in [n for n, _ in top_strategies] else "N/A"
            
            win_rate = self.first_place_count / self.total_tournaments if self.total_tournaments > 0 else 0
            top3_rate = self.top3_count / self.total_tournaments if self.total_tournaments > 0 else 0
            
            stats_lines = [
                f"Final Rank: {final_rank}/{len(results)}",
                f"1st Place Finishes: {self.first_place_count}/{self.total_tournaments} ({win_rate:.1%})",
                f"Top 3 Finishes: {self.top3_count}/{self.total_tournaments} ({top3_rate:.1%})",
                f"Cooperation Rate: {stats['cooperation_rate']:.2%}",
                f"States Explored: {stats['states_explored']}",
                f"Final Exploration: {stats['epsilon']:.4f}",
            ]
            
            for line in stats_lines:
                text = self.font_medium.render(line, True, self.text_color)
                self.display.blit(text, (100, y))
                y += 30
        
        pygame.display.flip()
        
        print("\n🏁 Final Leaderboard:")
        for i, (name, score) in enumerate(top_strategies, 1):
            print(f"{i}. {name:20s}: {score}")
        
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()
            time.sleep(0.1)

    def wrap_text(self, text, width):
        words = text.split()
        lines, current = [], []
        for w in words:
            current.append(w)
            if len(" ".join(current)) > width:
                lines.append(" ".join(current[:-1]))
                current = [w]
        if current:
            lines.append(" ".join(current))
        return lines