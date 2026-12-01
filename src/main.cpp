#include <SFML/Graphics.hpp>
#include <vector>
#include <random>
#include <iostream>
#include <fstream>
#include <chrono>
#include <thread>

#include <omp.h>

#include "fmm_tree.hpp"
#include "barnes_hut_tree.hpp"
#include "diagnostics.hpp"
// #include "scenes.hpp"

int main() {
	sf::Color p_color = sf::Color::Cyan;	
	const int screen_size = 1000;
	sf::RenderWindow window(sf::VideoMode({screen_size, screen_size}) , "Simulation");
	const int frame_rate = 60;
	window.setFramerateLimit(frame_rate);

	const double dt = 0.001;

	sf::Clock fpstimer;
	const sf::Font font("../assets/JetBrainsMonoNL-Regular.ttf");
	// Generate sources, uniformly distributed in a square + normally distributed around center
	std::mt19937 gen(42);
	std::normal_distribution<double> cluster(1.0 * screen_size / 2, 1.0 * screen_size / 10);
	std::uniform_real_distribution<double> uniform(100.0, screen_size * 1.0 - 100.0);

	// std::vector<fmm::Source> sources = scenes::makeSpiral(scenes::Galaxy{}, gen);
	// std::vector<fmm::Source> sources = scenes::makeCollision(gen);

	std::vector<fmm::Source> sources;
	Complex center{1.0 * screen_size / 2, 1.0 * screen_size / 2};
	for (size_t i = 0; i < 37500; i++) { 
		double x = cluster(gen), y = cluster(gen);
		while (x < 100 or x > screen_size - 100) x = cluster(gen);
		while (y < 100 or y > screen_size - 100) y = cluster(gen);
		sources.emplace_back(x, y, 10.0);
	}
	for (size_t i = 0; i < 12500; i++) 
		sources.emplace_back(uniform(gen), uniform(gen), 1.0);
	
	fmm::FmmTree tree(sources, 60, 10); // On my machine, optimal 60 particle/box
	// fmm::BhTree tree(sources, 1, 1);
	tree.buildTree();
	for (size_t i = 0; i < sources.size(); ++i) {
		Complex disp = sources[i].position - center;
		double r  = std::abs(disp);
		double v2 = -(tree.forces[i] * std::conj(disp)).real();   // -(a · d)
		if (r > 0 && v2 > 0) sources[i].velocity = Complex{0, 1} * disp / r * std::sqrt(v2);
	}

	bool drawBoxes = false; // Draw bounding boxes of all quadtree nodes
	constexpr int frame_limit = 1800; // Used for performance collection (1800 = 30 seconds), uncomment below to use
	int tot_frames = 0;
	float tot_time = 0, max_time = 0, min_time = 100;
	float times[frame_limit];
	double l2 = 0, avg_error = 0, max_error = 0;

	while (window.isOpen()) {
		while (const std::optional event = window.pollEvent()) {
			if (event->is<sf::Event::Closed>()) window.close();

			else if (const auto* keyPressed = event->getIf<sf::Event::KeyPressed>()) {
				if (keyPressed->scancode == sf::Keyboard::Scancode::Escape) window.close();
			}
		}
		fpstimer.restart();
		window.clear(sf::Color::Black);

		#pragma omp parallel for
		for (size_t i = 0; i < sources.size(); i++) {
			sources[i].velocity += 0.5 * tree.forces[i] * dt;
			sources[i].position += sources[i].velocity * dt;
		}

		tree.buildTree();
		
		if (drawBoxes) {
			auto boxes = tree.getBoxGeometries();
			sf::VertexArray box_va(sf::PrimitiveType::Lines, boxes.size() * 8);
			sf::Color box_color(66, 191, 245);

			#pragma omp parallel for schedule(static)
			for (size_t i = 0; i < (int)boxes.size(); i++) {
				int id_b = i * 8;

				float cx = static_cast<float>(boxes[i].first.real());
				float cy = static_cast<float>(boxes[i].first.imag());
				float len = static_cast<float>(boxes[i].second / 2.0);

				sf::Vector2f tl(cx - len, cy - len);
				sf::Vector2f tr(cx + len, cy - len);
				sf::Vector2f br(cx + len, cy + len);
				sf::Vector2f bl(cx - len, cy + len);

				box_va[id_b    ] = sf::Vertex{tl, box_color};
				box_va[id_b + 1] = sf::Vertex{tr, box_color};

				box_va[id_b + 2] = sf::Vertex{tr, box_color};
				box_va[id_b + 3] = sf::Vertex{br, box_color};

				box_va[id_b + 4] = sf::Vertex{br, box_color};
				box_va[id_b + 5] = sf::Vertex{bl, box_color};

				box_va[id_b + 6] = sf::Vertex{bl, box_color};
				box_va[id_b + 7] = sf::Vertex{tl, box_color};
			}
			window.draw(box_va);
		}

		#pragma omp parallel for
		for (size_t i = 0; i < sources.size(); i++)
			sources[i].velocity += 0.5 * tree.forces[i] * dt;

		sf::VertexArray particle_va(sf::PrimitiveType::Points, sources.size());

		#pragma omp parallel for schedule(static)
		for (int i = 0; i < (int)sources.size(); ++i) {
			float cx = static_cast<float>(sources[i].position.real());
			float cy = static_cast<float>(sources[i].position.imag());
			
			particle_va[i] = sf::Vertex{sf::Vector2f(cx, cy), p_color};
		}

		window.draw(particle_va);

		float ms = 1.0 * fpstimer.getElapsedTime().asMicroseconds() / 1000;
		sf::Text number(font, std::to_string(ms) + "ms", 24);
		number.setFillColor(sf::Color::White);
		window.draw(number);
		window.display();

		min_time = std::min(min_time, ms);
		max_time = std::max(max_time, ms);
		tot_time += ms;
		times[tot_frames] = ms;
		
		fmm::ErrorData error = fmm::evaluateError(sources, tree.forces, 1000);
		l2 += error.l2_relative_error;
		avg_error += error.mean_absolute_error;
		max_error = std::max(max_error, error.max_absolute_error);

		tot_frames++;
		// if (tot_frames == frame_limit) break;
	}
	std::cout << min_time << ' ' << max_time << ' ' << tot_time / tot_frames << std::endl;
	std::cout << l2 / tot_frames << ' ' << avg_error / tot_frames << ' ' << max_error << std::endl;	
	
	return 0;
}
