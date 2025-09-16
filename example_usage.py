"""
Пример использования программы для подсчёта людей на видео
"""

from people_counter import PeopleCounter

def example_usage():
    # Создаём объект счётчика людей
    counter = PeopleCounter()  # Использует модель yolov8n.pt по умолчанию
    
    # Путь к видео файлу
    video_path = "test.mp4"  # Заменить на путь к видео
    
    # Обрабатываем видео
    results = counter.process_video(
        video_path=video_path,
        output_path="output_video.mp4",  # Сохранить обработанное видео
        show_video=True,                 # Показывать видео во время обработки
        save_stats=True                  # Сохранить статистику в файл
    )
    
    # Выводим результаты
    print(f"Максимальное количество людей: {results['max_people']}")
    print(f"Среднее количество людей: {results['avg_people']:.1f}")

if __name__ == "__main__":
    example_usage() 