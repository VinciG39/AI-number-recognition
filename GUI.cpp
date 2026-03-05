// GUI pre rozpoznávanie číslic - SDL2 verzia
// 8x8 pixel grid s real-time predikciou
// Kompiluj: g++ -o GUI.exe GUI.cpp -IC:/msys64/ucrt64/include/SDL2 -LC:/msys64/ucrt64/lib -lmingw32 -lSDL2main -lSDL2 -lSDL2_ttf -mwindows

#include <SDL.h>
#include <SDL_ttf.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#include "NeuralNet.cpp"

// ============== Globálne premenné ==============

static NeuralNet* g_net = nullptr;
static int g_grid[8][8] = {};
static int g_predicted = -1;
static double g_confidence = 0.0;
static std::vector<double> g_outputs;

// UI konštanty
static const int CELL_SIZE   = 60;
static const int GRID_LEFT   = 30;
static const int GRID_TOP    = 30;
static const int GRID_COLS   = 8;
static const int GRID_ROWS   = 8;
static const int GRID_WIDTH  = CELL_SIZE * GRID_COLS;
static const int GRID_HEIGHT = CELL_SIZE * GRID_ROWS;
static const int PANEL_LEFT  = GRID_LEFT + GRID_WIDTH + 30;
static const int PANEL_WIDTH = 300;
static const int WIN_WIDTH   = PANEL_LEFT + PANEL_WIDTH + 20;
static const int WIN_HEIGHT  = GRID_TOP + GRID_HEIGHT + 60;

// Stav kreslenia
static bool g_isDrawing = false;
static int  g_drawValue = 1;

// SDL2 + TTF
static SDL_Window*   g_window   = nullptr;
static SDL_Renderer* g_renderer = nullptr;
static TTF_Font*     g_fontBig     = nullptr;  // 56px
static TTF_Font*     g_fontMedium  = nullptr;  // 24px
static TTF_Font*     g_fontSmall   = nullptr;  // 18px
static TTF_Font*     g_fontTiny    = nullptr;  // 14px

// Tlačidlo Clear
static SDL_Rect g_btnClear = { PANEL_LEFT, GRID_TOP + GRID_HEIGHT - 45, 130, 40 };

// ============== Predikcia ==============

static int argmax(const std::vector<double>& v) {
    int idx = 0;
    for (size_t i = 1; i < v.size(); i++)
        if (v[i] > v[idx]) idx = (int)i;
    return idx;
}

static void runPrediction() {
    if (!g_net) return;
    std::vector<double> input(64);
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++)
            input[r * 8 + c] = (double)g_grid[r][c];
    g_outputs = g_net->forward(input);
    g_predicted = argmax(g_outputs);
    g_confidence = g_outputs[g_predicted];
}

// ============== Pomocné SDL vykresľovanie ==============

static void renderText(TTF_Font* font, const char* text, int x, int y,
                       SDL_Color color) {
    if (!font || !text || text[0] == '\0') return;
    SDL_Surface* surface = TTF_RenderText_Blended(font, text, color);
    if (!surface) return;
    SDL_Texture* texture = SDL_CreateTextureFromSurface(g_renderer, surface);
    SDL_Rect dst = { x, y, surface->w, surface->h };
    SDL_RenderCopy(g_renderer, texture, nullptr, &dst);
    SDL_DestroyTexture(texture);
    SDL_FreeSurface(surface);
}

static void renderTextCentered(TTF_Font* font, const char* text,
                                SDL_Rect area, SDL_Color color) {
    if (!font || !text || text[0] == '\0') return;
    SDL_Surface* surface = TTF_RenderText_Blended(font, text, color);
    if (!surface) return;
    SDL_Texture* texture = SDL_CreateTextureFromSurface(g_renderer, surface);
    SDL_Rect dst = {
        area.x + (area.w - surface->w) / 2,
        area.y + (area.h - surface->h) / 2,
        surface->w, surface->h
    };
    SDL_RenderCopy(g_renderer, texture, nullptr, &dst);
    SDL_DestroyTexture(texture);
    SDL_FreeSurface(surface);
}

static void drawFilledRect(SDL_Rect r, SDL_Color c) {
    SDL_SetRenderDrawColor(g_renderer, c.r, c.g, c.b, c.a);
    SDL_RenderFillRect(g_renderer, &r);
}

static void drawOutlineRect(SDL_Rect r, SDL_Color c) {
    SDL_SetRenderDrawColor(g_renderer, c.r, c.g, c.b, c.a);
    SDL_RenderDrawRect(g_renderer, &r);
}

// ============== Kreslenie scény ==============

static void paintGrid() {
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            SDL_Rect cell = {
                GRID_LEFT + c * CELL_SIZE,
                GRID_TOP  + r * CELL_SIZE,
                CELL_SIZE, CELL_SIZE
            };

            if (g_grid[r][c] == 1) {
                drawFilledRect(cell, {30, 30, 30, 255});
            } else {
                drawFilledRect(cell, {230, 230, 230, 255});
            }
            drawOutlineRect(cell, {160, 160, 160, 255});
        }
    }
}

static void paintPanel() {
    int x = PANEL_LEFT;
    int y = GRID_TOP;

    // Nadpis
    renderText(g_fontMedium, "Predikcia", x, y, {50, 50, 50, 255});
    y += 38;

    // Veľké číslo
    if (g_predicted >= 0) {
        char buf[4];
        sprintf(buf, "%d", g_predicted);
        renderText(g_fontBig, buf, x + 15, y, {0, 100, 200, 255});
    } else {
        renderText(g_fontSmall, "Nakresli cislo...", x, y + 15, {150, 150, 150, 255});
    }
    y += 80;

    // Confidence
    if (g_predicted >= 0) {
        char confBuf[64];
        sprintf(confBuf, "Confidence: %.1f%%", g_confidence * 100.0);
        renderText(g_fontSmall, confBuf, x, y, {80, 80, 80, 255});
    }
    y += 30;

    // Separator
    SDL_SetRenderDrawColor(g_renderer, 200, 200, 200, 255);
    SDL_RenderDrawLine(g_renderer, x, y, x + PANEL_WIDTH - 20, y);
    y += 12;

    // Bary pre všetky číslice
    if (!g_outputs.empty()) {
        double maxVal = *std::max_element(g_outputs.begin(), g_outputs.end());
        if (maxVal < 0.001) maxVal = 1.0;
        int barMaxWidth = PANEL_WIDTH - 80;

        for (int d = 0; d < 10; d++) {
            // Label
            char label[4];
            sprintf(label, "%d:", d);
            renderText(g_fontTiny, label, x, y + 1, {60, 60, 60, 255});

            // Bar
            int barWidth = (int)(g_outputs[d] / maxVal * barMaxWidth);
            if (barWidth < 2) barWidth = 2;
            SDL_Rect barRect = { x + 28, y + 1, barWidth, 16 };

            if (d == g_predicted) {
                drawFilledRect(barRect, {0, 120, 215, 255});
            } else {
                drawFilledRect(barRect, {180, 180, 180, 255});
            }

            // Hodnota
            char valBuf[16];
            sprintf(valBuf, "%.2f", g_outputs[d]);
            renderText(g_fontTiny, valBuf, x + 32 + barWidth, y + 1, {60, 60, 60, 255});

            y += 22;
        }
    }

    // Tlačidlo "Vyčistiť"
    drawFilledRect(g_btnClear, {0, 120, 215, 255});
    drawOutlineRect(g_btnClear, {0, 90, 170, 255});
    renderTextCentered(g_fontSmall, "Vycistit", g_btnClear, {255, 255, 255, 255});
}

static void paintHelpText() {
    renderText(g_fontTiny,
        "Klikni a tahaj myskou na kreslenie. Klikni na vyplneny pixel na vymazanie.",
        GRID_LEFT, GRID_TOP + GRID_HEIGHT + 15, {140, 140, 140, 255});
}

static void render() {
    SDL_SetRenderDrawColor(g_renderer, 245, 245, 245, 255);
    SDL_RenderClear(g_renderer);

    paintGrid();
    paintPanel();
    paintHelpText();

    SDL_RenderPresent(g_renderer);
}

// ============== Hit test ==============

static bool hitTestGrid(int mx, int my, int& row, int& col) {
    int c = (mx - GRID_LEFT) / CELL_SIZE;
    int r = (my - GRID_TOP)  / CELL_SIZE;
    if (c >= 0 && c < 8 && r >= 0 && r < 8 &&
        mx >= GRID_LEFT && my >= GRID_TOP &&
        mx < GRID_LEFT + GRID_WIDTH && my < GRID_TOP + GRID_HEIGHT)
    {
        row = r; col = c;
        return true;
    }
    return false;
}

static bool hitTestButton(int mx, int my, const SDL_Rect& btn) {
    return mx >= btn.x && mx < btn.x + btn.w &&
           my >= btn.y && my < btn.y + btn.h;
}

static void handleGridDraw(int mx, int my, bool isFirst) {
    int r, c;
    if (hitTestGrid(mx, my, r, c)) {
        if (isFirst) {
            g_drawValue = (g_grid[r][c] == 0) ? 1 : 0;
        }
        if (g_grid[r][c] != g_drawValue) {
            g_grid[r][c] = g_drawValue;
            runPrediction();
        }
    }
}

// ============== Nájdi font ==============

static TTF_Font* tryOpenFont(int size) {
    const char* paths[] = {
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    };
    for (auto p : paths) {
        TTF_Font* f = TTF_OpenFont(p, size);
        if (f) return f;
    }
    return nullptr;
}

// ============== Main ==============

int main(int argc, char* argv[]) {
    // 1) Načítaj model
    NeuralNet net({1});
    if (!net.loadModel("model/model.txt")) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Chyba",
            "Nepodarilo sa nacitat model.txt!\nNajprv spusti trening (Main.exe).", nullptr);
        return 1;
    }
    g_net = &net;

    // 2) Inicializácia SDL2
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "SDL_Init chyba: %s\n", SDL_GetError());
        return 1;
    }

    if (TTF_Init() != 0) {
        fprintf(stderr, "TTF_Init chyba: %s\n", TTF_GetError());
        SDL_Quit();
        return 1;
    }

    g_window = SDL_CreateWindow(
        "Rozpoznavanie cislic - 8x8 pixel grid",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        WIN_WIDTH, WIN_HEIGHT,
        SDL_WINDOW_SHOWN
    );
    if (!g_window) {
        fprintf(stderr, "SDL_CreateWindow chyba: %s\n", SDL_GetError());
        TTF_Quit(); SDL_Quit();
        return 1;
    }

    
    g_renderer = SDL_CreateRenderer(g_window, -1,
        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!g_renderer) {
        fprintf(stderr, "SDL_CreateRenderer chyba: %s\n", SDL_GetError());
        SDL_DestroyWindow(g_window); TTF_Quit(); SDL_Quit();
        return 1;
    }

    // 3) Načítaj fonty
    g_fontBig    = tryOpenFont(56);
    g_fontMedium = tryOpenFont(24);
    g_fontSmall  = tryOpenFont(18);
    g_fontTiny   = tryOpenFont(14);

    if (!g_fontSmall) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Chyba",
            "Nepodarilo sa nacitat ziadny systemovy font!", g_window);
        SDL_DestroyRenderer(g_renderer);
        SDL_DestroyWindow(g_window);
        TTF_Quit(); SDL_Quit();
        return 1;
    }

    // 4) Hlavná slučka
    bool running = true;
    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_QUIT:
                running = false;
                break;

            case SDL_MOUSEBUTTONDOWN:
                if (event.button.button == SDL_BUTTON_LEFT) {
                    int mx = event.button.x;
                    int my = event.button.y;

                    if (hitTestButton(mx, my, g_btnClear)) {
                        memset(g_grid, 0, sizeof(g_grid));
                        g_predicted = -1;
                        g_confidence = 0.0;
                        g_outputs.clear();
                    } else {
                        g_isDrawing = true;
                        handleGridDraw(mx, my, true);
                    }
                }
                break;

            case SDL_MOUSEMOTION:
                if (g_isDrawing) {
                    handleGridDraw(event.motion.x, event.motion.y, false);
                }
                break;

            case SDL_MOUSEBUTTONUP:
                if (event.button.button == SDL_BUTTON_LEFT) {
                    g_isDrawing = false;
                }
                break;
            }
        }

        render();
        SDL_Delay(16);
    }

    // 5) Cleanup
    if (g_fontBig)    TTF_CloseFont(g_fontBig);
    if (g_fontMedium) TTF_CloseFont(g_fontMedium);
    if (g_fontSmall)  TTF_CloseFont(g_fontSmall);
    if (g_fontTiny)   TTF_CloseFont(g_fontTiny);
    SDL_DestroyRenderer(g_renderer);
    SDL_DestroyWindow(g_window);
    TTF_Quit();
    SDL_Quit();

    return 0;
}
